"""MCP Server implementation with stdio, HTTP and WebSocket transports

This module implements a Model Context Protocol (MCP) server that communicates
over standard input/output using JSON-RPC 2.0, via HTTP POST endpoints, or
over WebSocket JSON-RPC frames.
The server exposes tools for:
- Web search
- Web scraping
- Image generation
- Shell / terminal command execution

Safe mode is on by default and the shell/terminal execution tool requires
an explicit ``G4F_MCP_SHELL=1`` opt-in; container detection alone never
enables it (see :mod:`g4f.mcp.sandbox`, issue #3652).  Over HTTP, the
privileged exec/write tools additionally require an authorized caller:
a valid ``G4F_API_KEY`` or a loopback connection.
"""

from __future__ import annotations

import base64
import ipaddress
import os
import re
import secrets
import sys
import json
import asyncio
import base64
import hashlib
import hmac
from email.utils import formatdate
from typing import Any, AsyncIterator, Awaitable, Callable, Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
from urllib.parse import unquote_plus

from ..debug import enable_logging
from ..cookies import read_cookie_files
from ..files import secure_filename
from ..image import EXTENSIONS_MAP
from ..image.copy_images import get_media_dir, copy_media, get_source_url

from .sandbox import detect_sandbox, safe_mode_enabled, shell_tool_enabled
from .mobile import get_mobile_tools
from .tools import (
    MarkItDownTool,
    TextToAudioTool,
    WebSearchTool,
    ImageGenerationTool,
    PythonExecuteTool,
    ShellExecuteTool,
    PolliPublishAppTool,
    FileReadTool,
    FileListTool,
    FileDeleteTool,
    ApplyPatchTool,
    CreateFileTool,
    FileWriteTool,
    ReplaceStringInFileTool,
    FetchWebpageTool,
    FileSearchGlobTool,
    GrepSearchTool,
    GithubRepoTool,
    GithubTextSearchTool,
    BrowserNavigateTool,
    BrowserEvaluateTool,
    BrowserScreenshotTool,
    BrowserSnapshotTool,
    BrowserCloseTool,
    BrowserClickSelectorTool,
    BrowserTypeSelectorTool,
    BrowserSelectSelectorTool,
    BrowserScrapeTool,
    BrowserExistsTool,
    NotebookCreateTool,
    NotebookListTool,
    BrowsingSearchTool,
    LiveFeedTool,
    BrowsingTriggerTool,
    BrowsingCatalogTool,
    FastBrowseTool,
    BrowsingExecuteTool,
)


SUPPORTED_PROTOCOL_VERSIONS = ("2024-11-05", "2025-03-26", "2025-06-18")
DEFAULT_PROTOCOL_VERSION = "2024-11-05"


def _json_default(value: Any) -> str:
    """Fallback serializer for tool payloads that are not JSON native."""
    return repr(value)


def format_tool_result(result: Any) -> Dict[str, Any]:
    """Wrap a raw tool payload in the MCP ``CallToolResult`` shape.

    The tools return plain dictionaries (for example
    ``{"url": ..., "content": "..."}``) for in-process callers. MCP clients
    expect ``{"content": [{"type": "text", "text": ...}], "isError": bool}``,
    so the raw payload is converted here. The complete payload is also exposed
    as ``structuredContent`` for clients that consume structured results.
    """
    raw = result if isinstance(result, dict) else {"result": result}
    data = dict(raw)
    is_error = bool(data.get("error"))
    text = data.pop("content", None)

    if isinstance(text, list) and text and all(
        isinstance(item, dict) and "type" in item for item in text
    ):
        # Already a list of MCP content blocks.
        blocks = text
    else:
        if text is None:
            text = (
                json.dumps(data, ensure_ascii=False, indent=2, default=_json_default)
                if data
                else ""
            )
        elif not isinstance(text, str):
            text = json.dumps(text, ensure_ascii=False, default=_json_default)
        blocks = [{"type": "text", "text": text}]
        if data:
            blocks.append(
                {
                    "type": "text",
                    "text": json.dumps(
                        data, ensure_ascii=False, indent=2, default=_json_default
                    ),
                }
            )

    payload: Dict[str, Any] = {"content": blocks, "isError": is_error}
    if raw:
        payload["structuredContent"] = raw
    return payload


@dataclass
class MCPRequest:
    """MCP request following JSON-RPC 2.0 format"""

    jsonrpc: str = "2.0"
    id: Optional[Union[int, str]] = None
    method: Optional[str] = None
    params: Optional[Dict[str, Any]] = None
    origin: Optional[str] = None
    user_id: Optional[str] = None
    workspace_secret: Optional[str] = None
    #: Whether the caller may use the privileged exec/write tools (see
    #: ``PRIVILEGED_TOOLS``).  In-process and stdio callers are the local
    #: user who launched the server, so they default to authorized; HTTP
    #: transports must set this from :func:`caller_authorized` so an
    #: unauthenticated remote caller cannot reach those tools.
    authorized: bool = True
    #: Return the raw tool payload instead of a spec compliant CallToolResult.
    #: Only used by the legacy WebMCP endpoint, which forwards results verbatim.
    legacy_result: bool = False


@dataclass
class MCPResponse:
    """MCP response following JSON-RPC 2.0 format"""

    jsonrpc: str = "2.0"
    id: Optional[Union[int, str]] = None
    result: Optional[Any] = None
    error: Optional[Dict[str, Any]] = None


def response_to_dict(response: MCPResponse) -> Dict[str, Any]:
    """Serialize an MCP response to its JSON-RPC wire object."""
    body: Dict[str, Any] = {"jsonrpc": response.jsonrpc, "id": response.id}
    if response.result is not None:
        body["result"] = response.result
    if response.error is not None:
        body["error"] = response.error
    return body


def parse_error_response(message: str, code: int = -32700) -> Dict[str, Any]:
    """Build a JSON-RPC error object with a null id."""
    return {
        "jsonrpc": "2.0",
        "id": None,
        "error": {"code": code, "message": message},
    }


class MCPConnection:
    """One client of a transport that stays open: stdio or a WebSocket.

    Requests are answered side by side. A tool can run for minutes, and
    clients restart a server that does not answer their pings meanwhile.
    """

    def __init__(
        self,
        server: "MCPServer",
        send: Callable[[str], Awaitable[None]],
        make_request: Callable[[Dict[str, Any]], MCPRequest],
    ) -> None:
        self._server = server
        self._send = send
        self._make_request = make_request
        self._running: Dict["asyncio.Task[None]", Any] = {}

    def receive(self, message: Union[str, bytes]) -> None:
        """Start to answer one JSON-RPC message."""
        data: Any = None
        error: Optional[Dict[str, Any]] = None
        try:
            data = json.loads(message)
        except (ValueError, RecursionError) as e:
            error = parse_error_response(f"Parse error: {str(e)}")
        else:
            if not isinstance(data, dict):
                error = parse_error_response(
                    "Invalid Request: expected a JSON-RPC object", -32600
                )
            elif data.get("method") == "notifications/cancelled":
                params = data.get("params")
                if isinstance(params, dict) and params.get("requestId") is not None:
                    self._cancel(params["requestId"])
                return
        task = asyncio.ensure_future(self._answer(data, error))
        self._running[task] = None if error else data.get("id")
        task.add_done_callback(lambda done: self._running.pop(done, None))

    def _cancel(self, request_id: Any) -> None:
        for task, running_id in list(self._running.items()):
            if running_id == request_id:
                task.cancel()

    async def _answer(self, data: Any, message: Optional[Dict[str, Any]]) -> None:
        if message is None:
            try:
                response = await self._server.handle_request(self._make_request(data))
                if response is None:
                    return  # Notifications are not answered.
                message = response_to_dict(response)
            except Exception as e:
                message = {
                    "jsonrpc": "2.0",
                    "id": data.get("id"),
                    "error": {"code": -32603, "message": f"Internal error: {str(e)}"},
                }
        try:
            await self._send(json.dumps(message, default=_json_default))
        except (OSError, RuntimeError) as e:
            sys.stderr.write(f"MCP client is gone: {e}\n")

    async def finish(self) -> None:
        """Wait for the answers that are still being written."""
        while self._running:
            await asyncio.gather(*self._running, return_exceptions=True)

    async def close(self) -> None:
        """Stop the running requests, because the client is gone."""
        for task in list(self._running):
            task.cancel()
        await self.finish()


#: Tools that duplicated another one. They are no longer listed (two tools for
#: one job only make the model choose), but calls by the old name still work.
#: name -> (canonical tool, argument renames, default arguments)
TOOL_ALIASES: Dict[str, Tuple[str, Dict[str, str], Dict[str, Any]]] = {
    # create_file(filePath, content) == file_write(path, content)
    "create_file": ("file_write", {"filePath": "path"}, {}),
    # github_repo(repo, query) == github_text_search(scope=repo, query), top 10
    "github_repo": ("github_text_search", {"repo": "scope"}, {"maxResults": 10}),
}


def resolve_tool_alias(name: str, arguments: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Map a call to a retired duplicate tool onto its canonical tool."""
    target, renames, defaults = TOOL_ALIASES[name]
    mapped = dict(defaults)
    for key, value in (arguments or {}).items():
        mapped[renames.get(key, key)] = value
    return target, mapped


#: Tools that execute code, write/delete workspace files, drive the
#: logged-in browser, publish, or act on the paired phone.  Over HTTP they
#: require an authorized caller (valid ``G4F_API_KEY`` or loopback); an
#: unauthenticated remote caller neither sees them in ``tools/list`` nor
#: can call them.  Read/search tools stay available so a keyless local
#: deployment keeps working as a read-only MCP server.
PRIVILEGED_TOOLS = frozenset({
    "shell_execute",
    "python_execute",
    "file_write",
    "file_delete",
    "apply_patch",
    "replace_string_in_file",
    "notebook_create",
    "polli_publish_app",
    "browser_evaluate",
    "browser_navigate",
    "browser_click_selector",
    "browser_type_selector",
    "browser_select_selector",
    "browser_close",
    "browsing_execute",
    # Android on-device actions (g4f.mcp.mobile).
    "turnOnFlashlight",
    "turnOffFlashlight",
    "createContact",
    "sendEmail",
    "showLocationOnMap",
    "openWifiSettings",
    "createCalendarEvent",
})

#: JSON-RPC error code for a privileged tool call by an unauthorized
#: caller; HTTP transports map it to 401.
UNAUTHORIZED_ERROR_CODE = -32001


def is_loopback_peer(peer: Optional[str]) -> bool:
    """True when ``peer`` (the direct TCP peer, never a forwarded header)
    is a loopback address."""
    if not peer:
        return False
    try:
        return ipaddress.ip_address(str(peer).strip()).is_loopback
    except ValueError:
        return False


def _api_key_candidate(headers: Any) -> Optional[str]:
    """Extract a candidate G4F API key from request headers."""
    if headers is None:
        return None
    get = headers.get
    for name in ("g4f-api-key", "x-api-key", "x-goog-api-key"):
        value = get(name)
        if value:
            return str(value)
    authorization = str(get("authorization") or "")
    scheme, _, credentials = authorization.partition(" ")
    credentials = credentials.strip()
    if not credentials:
        return None
    if scheme.lower() == "bearer":
        return credentials
    if scheme.lower() == "basic":
        try:
            decoded = base64.b64decode(credentials, validate=True).decode("utf-8")
        except (ValueError, UnicodeDecodeError):
            return None
        _, _, password = decoded.partition(":")
        return password or None
    return None


def caller_authorized(
    peer: Optional[str], headers: Any, api_key: Optional[str]
) -> bool:
    """Whether an HTTP caller may use the privileged MCP tools.

    - Requests the API dispatched in-process (internal trust token) were
      already authorized at their entry point.
    - When ``G4F_API_KEY`` is configured, the caller must present it
      (``Authorization: Bearer …``, Basic password, or ``g4f-api-key`` /
      ``x-api-key`` header), loopback or not.
    - Without an API key, only a direct loopback connection is trusted.
      A published Docker port is *not* loopback from inside the
      container (the peer is the bridge gateway), so the default
      keyless Docker deployment denies privileged tools to the network
      while local single-user use keeps working.  Forwarded headers are
      never trusted for this decision; behind a reverse proxy, set
      ``G4F_API_KEY``.
    """
    from ..config import is_authenticated, is_internal_trusted

    if headers is not None and (
        is_internal_trusted(headers) or is_authenticated(headers)
    ):
        # Internal dispatch, or the API middleware already validated the
        # key (it strips the Authorization header, so it stamps a
        # per-process marker instead).
        return True
    expected = str(api_key).strip() if api_key else ""
    if expected:
        candidate = _api_key_candidate(headers)
        # As bytes: strings with non-ASCII letters raise a TypeError.
        return candidate is not None and secrets.compare_digest(
            str(candidate).encode(errors="surrogateescape"), expected.encode()
        )
    return is_loopback_peer(peer)


class MCPServer:
    """Model Context Protocol server for gpt4free

    This server exposes gpt4free capabilities through the MCP standard,
    allowing AI assistants to utilize web search, scraping, and image generation.
    """

    def __init__(self, safe_mode: Optional[bool] = None, github_token: Optional[str] = None) -> None:
        """Initialize MCP server with available tools

        Args:
            safe_mode: When ``True`` the server starts in safe mode, where
                callers cannot expand the Python sandbox module allowlist and
                listing the workspace root directory is blocked, and the
                shell tool is never registered.  When ``None`` (default)
                safe mode is on unless ``G4F_MCP_SAFE_MODE=0`` opts out;
                container detection alone never disables it.
        """
        self.sandboxed = detect_sandbox()
        explicit_safe_mode = safe_mode is True
        if safe_mode is None:
            safe_mode = safe_mode_enabled()
        self.safe_mode = safe_mode
        self.github_token = github_token
        self.tools: Dict[str, Any] = {
            "web_search": WebSearchTool(),
            "image_generation": ImageGenerationTool(),
            "text_to_audio": TextToAudioTool(),
            "mark_it_down": MarkItDownTool(),
            "python_execute": PythonExecuteTool(safe_mode=safe_mode),
            "polli_publish_app": PolliPublishAppTool(),
            "apply_patch": ApplyPatchTool(),
            "file_read": FileReadTool(),
            "file_list": FileListTool(safe_mode=safe_mode),
            "file_delete": FileDeleteTool(),
            "file_write": FileWriteTool(),
            "replace_string_in_file": ReplaceStringInFileTool(),
            "fetch_webpage": FetchWebpageTool(),
            "browsing_search": BrowsingSearchTool(),
            "live_feed": LiveFeedTool(),
            "browsing_triggers": BrowsingTriggerTool(),
            "browsing_apis": BrowsingCatalogTool(),
            "fast_browse": FastBrowseTool(),
            "browsing_execute": BrowsingExecuteTool(),
            "file_search_glob": FileSearchGlobTool(),
            "grep_search": GrepSearchTool(),
            "github_text_search": GithubTextSearchTool(False, self.github_token),
            "browser_navigate": BrowserNavigateTool(),
            "browser_evaluate": BrowserEvaluateTool(),
            "browser_screenshot": BrowserScreenshotTool(),
            "browser_snapshot": BrowserSnapshotTool(),
            "browser_click_selector": BrowserClickSelectorTool(),
            "browser_type_selector": BrowserTypeSelectorTool(),
            "browser_select_selector": BrowserSelectSelectorTool(),
            "browser_scrape": BrowserScrapeTool(),
            "browser_exists": BrowserExistsTool(),
            "browser_close": BrowserCloseTool(),
            "notebook_create": NotebookCreateTool(),
            "notebook_list": NotebookListTool(),
        }
        # Android on-device actions are provided by the app's native MCP
        # server. They stay absent on hosts that do not enable the bridge.
        self.tools.update(get_mobile_tools())
        # Shell execution requires the explicit G4F_MCP_SHELL=1 opt-in
        # (shell_tool_enabled); container detection never enables it.
        # An explicit safe mode (argument, demo mode, --safe) always wins
        # over the opt-in.  The default safe mode only restricts the
        # Python allowlist / workspace listing, so the opt-in alone is
        # enough for local single-user shell use.
        self.shell_enabled = shell_tool_enabled() and not explicit_safe_mode
        if self.shell_enabled:
            self.tools["shell_execute"] = ShellExecuteTool(safe_mode=False)
        description = (
            "MCP server providing web search, scraping, image generation, "
            "safe Python execution, workspace file management, and "
            "Pollinations app publishing capabilities"
        )
        if self.shell_enabled:
            description += ", plus shell/terminal command execution (G4F_MCP_SHELL opt-in)"
        self.server_info = {
            "name": "gpt4free-mcp-server",
            "version": "1.0.0",
            "description": description,
            "sandboxed": self.sandboxed,
            "safe_mode": self.safe_mode,
        }
        self._tool_list_cache: Optional[List[Dict[str, Any]]] = None

    def get_tool_list(self, authorized: bool = True) -> List[Dict[str, Any]]:
        """Get list of available tools with their schemas.

        The registry is immutable for the lifetime of the server, so build the
        schemas once and reuse them. Rebuilding several dozen dictionaries on
        every ``tools/list`` request adds avoidable latency to the MCP tools
        panel (and to clients that poll it).  Unauthorized callers do not
        see the privileged exec/write tools at all.
        """
        if self._tool_list_cache is None:
            self._tool_list_cache = [
                {
                    "name": name,
                    "description": tool.description,
                    "inputSchema": tool.input_schema,
                }
                for name, tool in self.tools.items()
            ]
        if authorized:
            return self._tool_list_cache
        return [
            tool for tool in self._tool_list_cache
            if tool["name"] not in PRIVILEGED_TOOLS
        ]

    async def handle_request(self, request: MCPRequest) -> Optional[MCPResponse]:
        """Handle incoming MCP request.

        Returns ``None`` for JSON-RPC notifications, which must not be
        answered (for example ``notifications/initialized``).
        """
        try:
            method = request.method
            params = request.params or {}

            if method and method.startswith("notifications/"):
                return None

            if not isinstance(params, dict):
                return MCPResponse(
                    id=request.id,
                    error={"code": -32602, "message": "Invalid params: expected an object"},
                )

            # Handle MCP protocol methods
            if method == "initialize":
                requested = params.get("protocolVersion")
                protocol_version = (
                    requested
                    if requested in SUPPORTED_PROTOCOL_VERSIONS
                    else DEFAULT_PROTOCOL_VERSION
                )
                result = {
                    "protocolVersion": protocol_version,
                    "serverInfo": self.server_info,
                    "capabilities": {"tools": {"listChanged": False}},
                }
                return MCPResponse(jsonrpc="2.0", id=request.id, result=result)

            elif method == "tools/list":
                result = {"tools": self.get_tool_list(authorized=request.authorized)}
                return MCPResponse(jsonrpc="2.0", id=request.id, result=result)

            elif method == "tools/call":
                tool_name = params.get("name")
                # Clients send null for a tool without arguments.
                tool_arguments = params.get("arguments") or {}
                if not isinstance(tool_arguments, dict):
                    return MCPResponse(
                        id=request.id,
                        error={
                            "code": -32602,
                            "message": "Invalid params: arguments must be an object",
                        },
                    )
                tool_arguments = dict(tool_arguments)
                tool_arguments.setdefault("origin", request.origin)
                # Pass through user identity and workspace secret so file tools
                # can resolve per-user workspace paths.
                if request.user_id:
                    tool_arguments.setdefault("user_id", request.user_id)
                if request.workspace_secret:
                    tool_arguments.setdefault("workspace_secret", request.workspace_secret)

                if tool_name not in self.tools and tool_name in TOOL_ALIASES:
                    tool_name, tool_arguments = resolve_tool_alias(tool_name, tool_arguments)

                if tool_name in PRIVILEGED_TOOLS and not request.authorized:
                    return MCPResponse(
                        jsonrpc="2.0",
                        id=request.id,
                        error={
                            "code": UNAUTHORIZED_ERROR_CODE,
                            "message": (
                                f"Tool '{tool_name}' requires authorization: "
                                "present the server's G4F_API_KEY or connect "
                                "from loopback"
                            ),
                        },
                    )

                if tool_name not in self.tools:
                    message = f"Tool not found: {tool_name}"
                    if tool_name == "shell_execute":
                        message = (
                            "Tool 'shell_execute' is disabled: set "
                            "G4F_MCP_SHELL=1 to opt in (and G4F_API_KEY "
                            "before exposing it on a network)"
                        )
                    return MCPResponse(
                        jsonrpc="2.0",
                        id=request.id,
                        error={
                            "code": -32601,
                            "message": message,
                        },
                    )

                tool = self.tools[tool_name]
                try:
                    raw_result = await tool.execute(tool_arguments)
                except Exception as e:
                    if request.legacy_result:
                        raise
                    # As a result, which the model reads and can react to. A
                    # protocol error only reaches the client.
                    raw_result = {"error": f"{type(e).__name__}: {e}"}
                if request.legacy_result:
                    result = raw_result
                else:
                    result = format_tool_result(raw_result)

                return MCPResponse(jsonrpc="2.0", id=request.id, result=result)

            elif method == "ping":
                return MCPResponse(jsonrpc="2.0", id=request.id, result={})

            elif method == "resources/list":
                return MCPResponse(
                    jsonrpc="2.0", id=request.id, result={"resources": []}
                )

            elif method == "resources/templates/list":
                return MCPResponse(
                    jsonrpc="2.0", id=request.id, result={"resourceTemplates": []}
                )

            elif method == "prompts/list":
                return MCPResponse(
                    jsonrpc="2.0", id=request.id, result={"prompts": []}
                )

            elif method == "logging/setLevel":
                return MCPResponse(jsonrpc="2.0", id=request.id, result={})

            else:
                return MCPResponse(
                    jsonrpc="2.0",
                    id=request.id,
                    error={"code": -32601, "message": f"Method not found: {method}"},
                )

        except Exception as e:
            return MCPResponse(
                jsonrpc="2.0",
                id=request.id,
                error={"code": -32603, "message": f"Internal error: {str(e)}"},
            )

    async def run(self) -> None:
        """Run the MCP server with stdio transport"""
        real_stdout = sys.stdout
        sys.stdout = sys.stderr

        try:
            # Write server info to stderr for debugging
            sys.stderr.write(
                f"Starting {self.server_info['name']} v{self.server_info['version']}\n"
            )
            sys.stderr.flush()

            async def send(message: str) -> None:
                real_stdout.write(message + "\n")
                real_stdout.flush()

            connection = MCPConnection(
                self,
                send,
                lambda data: MCPRequest(
                    jsonrpc=data.get("jsonrpc", "2.0"),
                    id=data.get("id"),
                    method=data.get("method"),
                    params=data.get("params"),
                ),
            )
            # The bytes: MCP is UTF-8, and Windows would decode them with the
            # code page of the system.
            stdin: Any = getattr(sys.stdin, "buffer", sys.stdin)
            loop = asyncio.get_running_loop()
            while True:
                line = await loop.run_in_executor(None, stdin.readline)
                if not line:
                    break
                if line.strip():
                    connection.receive(line)
            await connection.finish()
        finally:
            sys.stdout = real_stdout

    async def run_http(
        self, host: str = "0.0.0.0", port: int = 8765, origin: Optional[str] = None
    ) -> None:
        """Run the MCP server with HTTP and WebSocket transports

        JSON-RPC requests are accepted as HTTP POSTs to ``/mcp`` and as
        JSON-RPC text frames on a WebSocket at ``ws://host:port/mcp``.

        Args:
            host: Host to bind the HTTP server to
            port: Port to bind the HTTP server to
        """
        try:
            from aiohttp import web
        except ImportError:
            sys.stderr.write("Error: aiohttp is required for HTTP transport\n")
            sys.stderr.write("Install it with: pip install aiohttp\n")
            sys.exit(1)

        enable_logging()
        read_cookie_files()

        def request_origin(request: web.Request) -> str:
            """An explicit origin wins; otherwise this server's own origin
            for the host the client used (not the caller's Origin header)."""
            scheme = request.scheme
            if (request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower() == "https"
                    or '"https"' in request.headers.get("cf-visitor", "")):
                scheme = "https"  # TLS terminated by a proxy / cf tunnel
            host = request.headers.get("x-forwarded-host", "").split(",")[0].strip() or request.host
            return origin or f"{scheme}://{host}"

        def request_to_mcp(request: web.Request, request_data: Dict[str, Any]) -> MCPRequest:
            return MCPRequest(
                jsonrpc=request_data.get("jsonrpc", "2.0"),
                id=request_data.get("id"),
                method=request_data.get("method"),
                params=request_data.get("params"),
                origin=request_origin(request),
                user_id=request.headers.get("x-user-id"),
                workspace_secret=request.headers.get("x-workspace-secret"),
                # Privileged tools need a valid G4F_API_KEY or a loopback
                # peer; see caller_authorized.
                authorized=caller_authorized(
                    request.remote,
                    {key.lower(): value for key, value in request.headers.items()},
                    os.environ.get("G4F_API_KEY"),
                ),
            )

        async def handle_mcp_request(request: web.Request) -> web.Response:
            """Handle MCP JSON-RPC request over HTTP POST"""
            try:
                # Parse JSON-RPC request from POST body
                request_data = await request.json()
                if not isinstance(request_data, dict):
                    return web.json_response(
                        parse_error_response(
                            "Invalid Request: expected a JSON-RPC object", -32600
                        ),
                        status=400,
                    )
                mcp_request = request_to_mcp(request, request_data)

                # Handle request
                response = await self.handle_request(mcp_request)

                # Notifications are acknowledged without a JSON-RPC response.
                if response is None:
                    return web.Response(status=202)

                status = (
                    401
                    if response.error
                    and response.error.get("code") == UNAUTHORIZED_ERROR_CODE
                    else 200
                )
                return web.json_response(
                    response_to_dict(response),
                    status=status,
                    headers={"access-control-allow-origin": "*"},
                )

            except json.JSONDecodeError as e:
                return web.json_response(
                    parse_error_response(f"Parse error: {str(e)}"),
                    status=400,
                )
            except Exception as e:
                return web.json_response(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {
                            "code": -32603,
                            "message": f"Internal error: {str(e)}",
                        },
                    },
                    status=500,
                )

        async def handle_mcp_websocket(request: web.Request) -> web.WebSocketResponse:
            """Handle MCP JSON-RPC requests over a WebSocket.

            Each text frame carries one JSON-RPC object; each answered
            request gets one JSON-RPC response frame. Notifications are not
            answered (as with HTTP POST, where they return 202).
            """
            import aiohttp

            ws = web.WebSocketResponse()
            await ws.prepare(request)
            connection = MCPConnection(
                self, ws.send_str, lambda data: request_to_mcp(request, data)
            )
            try:
                async for message in ws:
                    if message.type in (aiohttp.WSMsgType.TEXT, aiohttp.WSMsgType.BINARY):
                        connection.receive(message.data)
                    elif message.type == aiohttp.WSMsgType.ERROR:
                        break
            finally:
                await connection.close()
            return ws

        async def handle_health(request: web.Request) -> web.Response:
            """Health check endpoint"""
            return web.json_response({"status": "ok", "server": self.server_info})

        async def handle_media(request: web.Request) -> web.StreamResponse:
            """Serve media files from generated_media directory"""
            filename = request.match_info.get("filename", "")
            if not filename:
                return web.Response(status=404, text="File not found")

            def get_timestamp(s: str) -> int:
                m = re.match("^[0-9]+", s)
                return int(m.group(0)) if m else 0

            media_dir = os.path.realpath(get_media_dir())
            clean_name = secure_filename(os.path.basename(filename))
            if not clean_name:
                return web.Response(status=404, text="File not found")

            target = os.path.realpath(os.path.join(media_dir, clean_name))
            if not target.startswith(media_dir + os.sep):
                return web.Response(status=403, text="Access denied")

            # Try URL-decoded filename if not found
            if not os.path.isfile(target):
                decoded_name = secure_filename(os.path.basename(unquote_plus(filename)))
                if decoded_name:
                    candidate = os.path.realpath(os.path.join(media_dir, decoded_name))
                    if candidate.startswith(media_dir + os.sep) and os.path.isfile(candidate):
                        target = candidate

            # Get file extension and mime type
            ext = os.path.splitext(filename)[1][1:].lower()
            mime_type = EXTENSIONS_MAP.get(ext, "application/octet-stream")

            # Try to fetch from backend if file doesn't exist
            if not os.path.isfile(target) and mime_type != "application/octet-stream":
                source_url = get_source_url(str(request.query_string))
                ssl = None
                if source_url is not None:
                    try:
                        await copy_media([source_url], target=target, ssl=ssl)
                        sys.stderr.write(f"File copied from {source_url}\n")
                    except Exception as e:
                        sys.stderr.write(f"Download failed: {source_url} - {e}\n")
                        return web.Response(status=404, text="File not found")

            if not os.path.isfile(target):
                return web.Response(status=404, text="File not found")

            # Build response headers
            stat_result = os.stat(target)
            headers = {
                "cache-control": "public, max-age=31536000",
                "last-modified": formatdate(get_timestamp(filename), usegmt=True),
                "etag": f'"{hashlib.md5(filename.encode(), usedforsecurity=False).hexdigest()}"',
                "content-length": str(stat_result.st_size),
                "content-type": mime_type,
                "access-control-allow-origin": "*",
            }

            # Check for conditional request
            if_none_match = request.headers.get("if-none-match")
            if if_none_match:
                etag = headers["etag"]
                if etag in [tag.strip(" W/") for tag in if_none_match.split(",")]:
                    return web.Response(status=304, headers=headers)

            # Serve the file
            return web.FileResponse(target, headers=headers)

        async def handle_synthesize(request: web.Request) -> web.Response:
            """Handle synthesize requests for text-to-speech"""
            provider_name = request.match_info.get("provider", "")
            if not provider_name:
                return web.Response(status=400, text="Provider not specified")

            try:
                from ..Provider import ProviderUtils

                provider_handler = ProviderUtils.convert.get(provider_name)
                if provider_handler is None:
                    return web.Response(
                        status=404, text=f"Provider not found: {provider_name}"
                    )
            except Exception as e:
                return web.Response(
                    status=404, text=f"Provider not found: {provider_name}"
                )

            if not hasattr(provider_handler, "synthesize"):
                return web.Response(
                    status=500,
                    text=f"Provider doesn't support synthesize: {provider_name}",
                )

            # Get query parameters
            params = dict(request.query)

            try:
                # Call the synthesize method
                response_data = provider_handler.synthesize(params)

                # Handle async generator
                async def generate() -> AsyncIterator[bytes]:
                    async for chunk in response_data:
                        yield chunk

                content_type = getattr(
                    provider_handler,
                    "synthesize_content_type",
                    "application/octet-stream",
                )
                return web.Response(
                    body=b"".join([chunk async for chunk in generate()]),
                    content_type=content_type,
                    headers={
                        "cache-control": "max-age=604800",
                        "access-control-allow-origin": "*",
                    },
                )
            except Exception as e:
                sys.stderr.write(f"Synthesize error: {e}\n")
                return web.Response(status=500, text="Synthesize error: An internal error occurred")

        _WORKSPACE_SAFE_TYPES: Dict[str, str] = {
            "html": "text/html; charset=utf-8",
            "htm": "text/html; charset=utf-8",
            "css": "text/css; charset=utf-8",
            "js": "application/javascript; charset=utf-8",
            "mjs": "application/javascript; charset=utf-8",
            "json": "application/json; charset=utf-8",
            "txt": "text/plain; charset=utf-8",
            "md": "text/markdown; charset=utf-8",
            "svg": "image/svg+xml",
            "png": "image/png",
            "jpg": "image/jpeg",
            "jpeg": "image/jpeg",
            "gif": "image/gif",
            "webp": "image/webp",
            "ico": "image/x-icon",
            "woff": "font/woff",
            "woff2": "font/woff2",
            "ttf": "font/ttf",
            "otf": "font/otf",
        }

        async def handle_pa_providers(request: web.Request) -> web.Response:
            """List all PA providers from workspace."""
            from .pa_provider import get_pa_registry

            # Loading provider files can touch the filesystem and execute
            # sandboxed code; keep it off the server event loop.
            providers = await asyncio.to_thread(
                get_pa_registry().list_providers
            )
            return web.json_response(
                providers, headers={"access-control-allow-origin": "*"}
            )

        def secret_identity(
            request: web.Request,
        ) -> Tuple[str, Optional[str], Optional[str], bool]:
            """Resolve /v1/secret/* identity from proof, not bare x-user-id.

            Mirrors the API server (#3653): a Basic-auth username validated
            against the configured API key wins over x-user-id, and storage
            is namespaced by hash(user_id, workspace_secret) in
            pa_provider.  When an API key is configured, secret routes
            additionally require the key, a validated Basic login, the
            workspace secret, or a secret-request creator token — this
            standalone server otherwise has no auth layer at all.
            Returns (user_id, workspace_secret, authenticated_user, authorized).
            """
            from ..config import AppConfig

            api_key = AppConfig.g4f_api_key
            authenticated_user: Optional[str] = None
            authorization = request.headers.get("Authorization", "")
            scheme, _, credentials = authorization.partition(" ")
            if api_key and scheme.lower() == "basic" and credentials:
                try:
                    decoded = base64.b64decode(credentials, validate=True).decode(
                        "utf-8"
                    )
                except (ValueError, UnicodeDecodeError):
                    decoded = ""
                username, _, password = decoded.partition(":")
                # As bytes: strings with non-ASCII letters raise a TypeError.
                if username and hmac.compare_digest(password.encode(), api_key.encode()):
                    authenticated_user = username
            workspace_secret = request.headers.get("x-workspace-secret", "") or None
            user_id = authenticated_user or request.headers.get("x-user-id") or ""
            if not api_key or authenticated_user or workspace_secret:
                authorized = True
            elif request.headers.get("x-secret-request-token"):
                authorized = True
            else:
                candidate = (
                    credentials
                    if scheme.lower() == "bearer"
                    else request.headers.get("x-api-key")
                    or request.headers.get("g4f-api-key")
                    or ""
                )
                authorized = bool(candidate) and hmac.compare_digest(
                    candidate.encode(errors="surrogateescape"), api_key.encode()
                )
            return user_id, workspace_secret, authenticated_user, authorized

        async def handle_pa_file(request: web.Request) -> web.Response:
            """Securely serve a workspace file for browser rendering.

            Only files within the workspace directory (``~/.g4f/workspace`` by
            default, overridable with ``G4F_DIR``) are served.  Path traversal
            is blocked.  Only the MIME types in ``_WORKSPACE_SAFE_TYPES`` are
            allowed — ``.py``, ``.env``, and other sensitive types return 403.
            HTML files are served with a ``Content-Security-Policy: sandbox``
            header so they run in an isolated null origin.

            When ``x-user-id`` and ``x-workspace-secret`` headers are present,
            files are resolved from the user's secret workspace first, falling
            back to the root workspace.
            """
            from .pa_provider import resolve_workspace_path

            file_path = request.match_info.get("file_path", "")
            user_id, workspace_secret, _, _ = secret_identity(request)
            try:
                resolved, workspace = resolve_workspace_path(
                    file_path, user_id=user_id, workspace_secret=workspace_secret, for_write=False
                )
                # Security: ensure the resolved path is still inside the workspace directory
                resolved.relative_to(workspace)
            except (ValueError, Exception):
                return web.Response(status=403, text="Path traversal is not allowed")

            if not resolved.exists() or not resolved.is_file():
                return web.Response(status=404, text=f"File not found: {file_path}")

            ext = resolved.suffix.lstrip(".").lower()
            mime = _WORKSPACE_SAFE_TYPES.get(ext)
            if mime is None:
                return web.Response(status=403, text=f"File type not allowed: .{ext}")

            content = resolved.read_bytes()
            headers: Dict[str, str] = {"access-control-allow-origin": "*"}
            if ext in ("html", "htm"):
                req_origin = f"{request.scheme}://{request.host}"
                headers["content-security-policy"] = (
                    f"sandbox allow-scripts allow-forms allow-popups allow-same-origin; "
                    f"default-src {req_origin} https://g4f.space; "
                    f"img-src {req_origin} data: blob: https:; "
                    f"media-src {req_origin} blob: https:; "
                    f"font-src {req_origin} https:; "
                    f"style-src {req_origin} 'unsafe-inline' https:; "
                    f"script-src {req_origin} 'unsafe-inline' https:; "
                    f"connect-src {req_origin} https: wss:; "
                    f"frame-src {req_origin}"
                )
            return web.Response(
                body=content, content_type=mime.split(";")[0].strip(), headers=headers
            )

        # Secret routes: identity from proof (see secret_identity), creator
        # token for polling/cancelling secret requests, workspace-secret
        # proof for listing/confirming them.  Same rules as g4f/api.
        async def handle_secret_conversations_list(request: web.Request) -> web.Response:
            """List all secret conversations for the proved identity."""
            from .pa_provider import list_secret_conversations

            user_id, workspace_secret, authenticated_user, authorized = secret_identity(request)
            if not authorized:
                return web.json_response({"error": "Unauthorized"}, status=401)
            if not user_id:
                return web.json_response(
                    {"error": "User ID is required"}, status=401
                )
            return web.json_response(
                {
                    "conversations": list_secret_conversations(
                        user_id, workspace_secret, authenticated_user
                    )
                },
                headers={"access-control-allow-origin": "*"},
            )

        async def handle_secret_conversations_save(request: web.Request) -> web.Response:
            """Save a conversation to the user's secret workspace."""
            from .pa_provider import save_secret_conversation

            user_id, workspace_secret, authenticated_user, authorized = secret_identity(request)
            if not authorized:
                return web.json_response({"error": "Unauthorized"}, status=401)
            if not user_id:
                return web.json_response(
                    {"error": "User ID is required"}, status=401
                )
            try:
                body = await request.json()
            except Exception:
                return web.json_response({"error": "Invalid JSON body"}, status=400)
            result = save_secret_conversation(
                user_id, body, workspace_secret, authenticated_user
            )
            return web.json_response(
                result, headers={"access-control-allow-origin": "*"}
            )

        async def handle_secret_conversations_sync(request: web.Request) -> web.Response:
            """Sync (upload) multiple conversations to the user's secret workspace."""
            from .pa_provider import save_secret_conversation

            user_id, workspace_secret, authenticated_user, authorized = secret_identity(request)
            if not authorized:
                return web.json_response({"error": "Unauthorized"}, status=401)
            if not user_id:
                return web.json_response(
                    {"error": "User ID is required"}, status=401
                )
            try:
                body = await request.json()
            except Exception:
                return web.json_response({"error": "Invalid JSON body"}, status=400)
            conversations = body.get("conversations", []) if isinstance(body, dict) else body
            saved = 0
            errors = []
            for conv in conversations:
                res = save_secret_conversation(
                    user_id, conv, workspace_secret, authenticated_user
                )
                if res.get("saved"):
                    saved += 1
                else:
                    errors.append(res.get("error", "Unknown error"))
            return web.json_response(
                {"saved": saved, "errors": errors},
                headers={"access-control-allow-origin": "*"},
            )

        async def handle_secret_conversation_get(request: web.Request) -> web.Response:
            """Retrieve a single secret conversation by ID.

            End-to-end clients send ``x-raw-blob: true`` to receive the stored
            ciphertext untouched so they can decrypt it locally.  The raw
            blob is namespace-scoped: without the workspace secret (or Basic
            auth) it is not found.
            """
            from .pa_provider import (
                get_secret_conversation,
                get_secret_conversation_blob,
            )

            user_id, workspace_secret, authenticated_user, authorized = secret_identity(request)
            if not authorized:
                return web.json_response({"error": "Unauthorized"}, status=401)
            if not user_id:
                return web.json_response(
                    {"error": "User ID is required"}, status=401
                )
            conv_id = request.match_info.get("conversation_id", "")
            if request.headers.get("x-raw-blob", "").lower() == "true":
                blob = get_secret_conversation_blob(
                    user_id, conv_id, workspace_secret, authenticated_user
                )
                if blob is None:
                    return web.json_response(
                        {"error": f"Conversation '{conv_id}' not found"}, status=404
                    )
                return web.Response(
                    body=blob,
                    content_type="application/octet-stream",
                    headers={
                        "access-control-allow-origin": "*",
                        "cache-control": "no-store",
                    },
                )
            conv = get_secret_conversation(
                user_id, conv_id, workspace_secret, authenticated_user
            )
            if conv is None:
                return web.json_response(
                    {"error": f"Conversation '{conv_id}' not found"}, status=404
                )
            return web.json_response(conv, headers={"access-control-allow-origin": "*"})

        async def handle_secret_conversation_delete(request: web.Request) -> web.Response:
            """Delete a secret conversation by ID (namespace-scoped)."""
            from .pa_provider import delete_secret_conversation

            user_id, workspace_secret, authenticated_user, authorized = secret_identity(request)
            if not authorized:
                return web.json_response({"error": "Unauthorized"}, status=401)
            if not user_id:
                return web.json_response(
                    {"error": "User ID is required"}, status=401
                )
            conv_id = request.match_info.get("conversation_id", "")
            deleted = delete_secret_conversation(
                user_id, conv_id, workspace_secret, authenticated_user
            )
            if not deleted:
                return web.json_response(
                    {"error": f"Conversation '{conv_id}' not found"}, status=404
                )
            return web.json_response(
                {"deleted": True, "id": conv_id},
                headers={"access-control-allow-origin": "*"},
            )

        # ── Cross-device workspace secret sharing ───────────────────────────

        async def handle_secret_request_create(request: web.Request) -> web.Response:
            """Create a pending secret-sharing request from a new device.

            Returns a one-time creator token; polling requires it.
            """
            from .pa_provider import create_secret_request

            user_id, _, _, authorized = secret_identity(request)
            if not authorized:
                return web.json_response({"error": "Unauthorized"}, status=401)
            if not user_id:
                return web.json_response(
                    {"error": "User ID is required"}, status=401
                )
            device_name = ""
            try:
                body = await request.json()
                device_name = body.get("device_name", "") if isinstance(body, dict) else ""
            except Exception:
                pass
            result = create_secret_request(user_id, device_name)
            return web.json_response(
                result, headers={"access-control-allow-origin": "*"}
            )

        async def handle_secret_request_list(request: web.Request) -> web.Response:
            """List pending secret-sharing requests (workspace-secret proof)."""
            from .pa_provider import list_secret_requests

            user_id, workspace_secret, authenticated_user, authorized = secret_identity(request)
            if not authorized:
                return web.json_response({"error": "Unauthorized"}, status=401)
            if not user_id:
                return web.json_response(
                    {"error": "User ID is required"}, status=401
                )
            try:
                requests_list = list_secret_requests(
                    user_id, workspace_secret, authenticated_user
                )
            except PermissionError as exc:
                return web.json_response({"error": str(exc)}, status=403)
            return web.json_response(
                {"requests": requests_list},
                headers={"access-control-allow-origin": "*"},
            )

        async def handle_secret_request_confirm(request: web.Request) -> web.Response:
            """Confirm a secret request by sending the workspace secret."""
            from .pa_provider import confirm_secret_request

            user_id, _, authenticated_user, authorized = secret_identity(request)
            if not user_id:
                return web.json_response(
                    {"error": "User ID is required"}, status=401
                )
            try:
                body = await request.json()
            except Exception:
                return web.json_response({"error": "Invalid JSON body"}, status=400)
            request_id = body.get("request_id", "")
            workspace_secret = body.get("workspace_secret", "")
            if not request_id or not workspace_secret:
                return web.json_response(
                    {"error": "request_id and workspace_secret are required"}, status=400
                )
            if not authorized and not workspace_secret:
                return web.json_response({"error": "Unauthorized"}, status=401)
            try:
                result = confirm_secret_request(
                    user_id, request_id, workspace_secret, authenticated_user
                )
            except PermissionError as exc:
                return web.json_response({"error": str(exc)}, status=403)
            if "error" in result:
                return web.json_response(result, status=404)
            return web.json_response(
                result, headers={"access-control-allow-origin": "*"}
            )

        async def handle_secret_request_poll(request: web.Request) -> web.Response:
            """Poll a secret request; requires the creator token header."""
            from .pa_provider import poll_secret_request

            user_id, _, _, authorized = secret_identity(request)
            if not authorized:
                return web.json_response({"error": "Unauthorized"}, status=401)
            if not user_id:
                return web.json_response(
                    {"error": "User ID is required"}, status=401
                )
            request_id = request.match_info.get("request_id", "")
            result = poll_secret_request(
                user_id,
                request_id,
                request.headers.get("x-secret-request-token") or None,
            )
            if result.get("status") == "forbidden":
                return web.json_response(
                    {"error": "Secret request token is required"}, status=403
                )
            return web.json_response(
                result, headers={"access-control-allow-origin": "*"}
            )

        async def handle_secret_request_delete(request: web.Request) -> web.Response:
            """Cancel a secret-sharing request (creator token or secret proof)."""
            from .pa_provider import delete_secret_request

            user_id, workspace_secret, authenticated_user, authorized = secret_identity(request)
            if not authorized:
                return web.json_response({"error": "Unauthorized"}, status=401)
            if not user_id:
                return web.json_response(
                    {"error": "User ID is required"}, status=401
                )
            request_id = request.match_info.get("request_id", "")
            try:
                deleted = delete_secret_request(
                    user_id,
                    request_id,
                    request.headers.get("x-secret-request-token") or None,
                    workspace_secret,
                    authenticated_user,
                )
            except PermissionError as exc:
                return web.json_response({"error": str(exc)}, status=403)
            if not deleted:
                return web.json_response(
                    {"error": "Request not found"}, status=404
                )
            return web.json_response(
                {"deleted": True, "request_id": request_id},
                headers={"access-control-allow-origin": "*"},
            )

        async def handle_options(request: web.Request) -> web.Response:
            return web.Response(
                headers={
                    "access-control-allow-origin": "*",
                    "access-control-allow-methods": "POST, GET, OPTIONS",
                    "access-control-allow-headers": (
                        "Content-Type, Authorization, x-user-id, x-workspace-secret, "
                        "x-raw-blob, x-secret-request-token, Mcp-Protocol-Version, "
                        "Mcp-Session-Id, Last-Event-ID"
                    ),
                    "access-control-expose-headers": "Mcp-Session-Id",
                }
            )

        # Create aiohttp application
        app = web.Application()
        app.router.add_options("/mcp", handle_options)
        app.router.add_post("/mcp", handle_mcp_request)
        app.router.add_get("/mcp", handle_mcp_websocket)
        app.router.add_get("/mcp/ws", handle_mcp_websocket)
        app.router.add_get("/health", handle_health)
        app.router.add_get("/media/{filename:.*}", handle_media)
        app.router.add_get("/backend-api/v2/synthesize/{provider}", handle_synthesize)
        app.router.add_get("/pa/providers", handle_pa_providers)
        app.router.add_get("/pa/files/{file_path:.*}", handle_pa_file)
        app.router.add_get("/v1/secret/conversations", handle_secret_conversations_list)
        app.router.add_post("/v1/secret/conversations", handle_secret_conversations_save)
        app.router.add_post("/v1/secret/conversations/sync", handle_secret_conversations_sync)
        app.router.add_get("/v1/secret/conversations/{conversation_id}", handle_secret_conversation_get)
        app.router.add_delete("/v1/secret/conversations/{conversation_id}", handle_secret_conversation_delete)
        app.router.add_post("/v1/secret/request", handle_secret_request_create)
        app.router.add_get("/v1/secret/requests", handle_secret_request_list)
        app.router.add_post("/v1/secret/request/confirm", handle_secret_request_confirm)
        app.router.add_get("/v1/secret/request/{request_id}", handle_secret_request_poll)
        app.router.add_delete("/v1/secret/request/{request_id}", handle_secret_request_delete)

        # Start server
        sys.stderr.write(
            f"Starting {self.server_info['name']} v{self.server_info['version']} (HTTP mode)\n"
        )
        sys.stderr.write(f"Listening on http://{host}:{port}\n")
        sys.stderr.write(f"MCP endpoint: http://{host}:{port}/mcp\n")
        sys.stderr.write(f"MCP WebSocket: ws://{host}:{port}/mcp\n")
        sys.stderr.write(f"Health check: http://{host}:{port}/health\n")
        sys.stderr.write(f"Media files: http://{host}:{port}/media/{{filename}}\n")
        sys.stderr.write(f"PA providers: http://{host}:{port}/pa/providers\n")
        sys.stderr.write(f"PA files: http://{host}:{port}/pa/files/{{path}}\n")
        sys.stderr.flush()

        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, host, port)
        await site.start()

        # Keep server running
        try:
            await asyncio.Event().wait()
        except KeyboardInterrupt:
            sys.stderr.write("\nShutting down HTTP server...\n")
            sys.stderr.flush()
        finally:
            await runner.cleanup()


def main(
    http: bool = False,
    host: str = "0.0.0.0",
    port: int = 8765,
    origin: Optional[str] = None,
    safe: Optional[bool] = None,
) -> None:
    """Main entry point for MCP server

    Args:
        http: If True, use HTTP transport instead of stdio
        host: Host to bind HTTP server to (only used when http=True)
        port: Port to bind HTTP server to (only used when http=True)
        safe: True forces safe mode (and disables the shell tool), False
            forces it off; ``None`` (default) keeps safe mode on unless
            ``G4F_MCP_SAFE_MODE=0``.  The shell tool additionally requires
            the ``G4F_MCP_SHELL=1`` opt-in in every environment.
    """
    server = MCPServer(safe_mode=safe, github_token=os.environ.get("GITHUB_TOKEN"))
    sys.stderr.write(
        f"Safe mode: {'enabled' if server.safe_mode else 'disabled'}"
        f" (sandboxed: {'yes' if server.sandboxed else 'no'})"
        f" | shell_execute: {'active' if server.shell_enabled else 'disabled'}\n"
    )
    sys.stderr.flush()
    if http:
        asyncio.run(server.run_http(host, port, origin))
    else:
        asyncio.run(server.run())


if __name__ == "__main__":
    main()
