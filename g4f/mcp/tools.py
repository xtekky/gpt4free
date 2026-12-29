"""MCP Tools for gpt4free

This module provides MCP tool implementations that wrap gpt4free capabilities:
- WebSearchTool: Web search using ddg search
- WebScrapeTool: Web page scraping and content extraction
- ImageGenerationTool: Image generation using various AI providers
- PythonExecuteTool: Safe Python code execution with whitelisted modules
- ShellExecuteTool: Shell/terminal command execution (disabled automatically
  when safe mode is active, e.g. on normal host installs)
- FileReadTool: Read files from the workspace directory (supports startLine/endLine)
- FileSearchTool: Search files and file contents in the workspace
- FileWriteTool: Write files to the workspace directory
- FileListTool: List files in the workspace directory
- FileDeleteTool: Delete files from the workspace directory
- BrowserNavigateTool / BrowserEvaluateTool / BrowserScreenshotTool / BrowserCloseTool:
  Browser automation over a shared Chrome DevTools Protocol session that is
  closed automatically after an idle period
- PolliPublishAppTool: Publish a static app from the workspace to
  ``https://<name>.pollinations.app`` through the Pollinations CLI
"""

from __future__ import annotations

from typing import Any, Dict, Iterator, List, Optional, Tuple, TYPE_CHECKING, cast
from abc import ABC, abstractmethod
import asyncio
import base64
import fnmatch
import inspect
import json
import math
import os
import signal
import re
import shutil
import time
import urllib.parse
from pathlib import Path

from .. import debug
from ..har import sanitize_har_text
from aiohttp import ClientSession

if TYPE_CHECKING:
    from ..requests.cdp import CDPSession


class MCPTool(ABC):
    """Base class for MCP tools"""

    def __init__(self, safe_mode: bool = False, github_token: Optional[str] = None) -> None:
        """Initialize tool with optional safe mode.

        Args:
            safe_mode: When ``True`` the tool operates in a restricted mode
                where callers cannot expand the module allowlist and certain
                sensitive listing operations are blocked.
        """
        self.safe_mode = safe_mode
        self.github_token = github_token

    @property
    @abstractmethod
    def description(self) -> str:
        """Tool description"""
        pass

    @property
    @abstractmethod
    def input_schema(self) -> Dict[str, Any]:
        """JSON schema for tool input parameters"""
        pass

    @abstractmethod
    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Execute the tool with given arguments

        Args:
            arguments: Tool input arguments matching the input_schema

        Returns:
            Dict containing either results or an error key with error message
        """
        pass

    def is_hidden_file(self, file: str) -> bool:
        """Check if a file is hidden"""
        return any((self.safe_mode and part.startswith(".")) or part in ["__pycache__", ".git"] for part in str(file).replace("\\", "/").split("/"))


    def walk_files(self, start: "Path | str") -> Iterator[Tuple[str, List[str], List[str]]]:
        """os.walk() without dependency, cache and hidden folders."""
        for dirpath, dirnames, filenames in os.walk(start, followlinks=False):
            # Prune heavy directories instead of descending into them.
            dirnames[:] = sorted(
                name
                for name in dirnames
                if name not in SKIP_SCAN_DIRS
                and not (self.safe_mode and name.startswith("."))
            )
            yield dirpath, dirnames, sorted(filenames)


class WebSearchTool(MCPTool):
    """Web search tool using gpt4free's search capabilities"""

    @property
    def description(self) -> str:
        return "Search the web for information using DuckDuckGo. Returns search results with titles, URLs, and snippets."

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query to execute",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of results to return (default: 5)",
                    "default": 5,
                },
                "region": {
                    "type": "string",
                    "description": "Search region (default: en-us)",
                },
            },
            "required": ["query"],
        }

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Execute web search

        Returns:
            Dict[str, Any]: Search results or error message
        """
        from ..Provider.search.CachedSearch import CachedSearch

        query = arguments.get("query", "")
        max_results = arguments.get("max_results", 5)
        region = arguments.get("region", "en-us")

        if not query:
            return {"error": "Query parameter is required"}

        try:
            # Perform search - query parameter is used for search execution
            # and prompt parameter holds the content to be searched
            from ..Provider.search.DDGS import SearchResults

            search_results = cast(SearchResults, await anext(
                CachedSearch.create_async_generator(
                    "", [], prompt=query, max_results=max_results, region=region
                )
            ))

            return {"query": query, **search_results.get_dict()}

        except Exception as e:
            return {"error": f"Search failed: {str(e)}"}


class ImageGenerationTool(MCPTool):
    """Image generation tool using gpt4free's image generation capabilities"""

    @property
    def description(self) -> str:
        return "Generate images from text prompts using AI image generation providers. Returns a URL to the generated image."

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "The text prompt describing the image to generate",
                },
                "model": {
                    "type": "string",
                    "description": "The image generation model to use (default: flux)",
                    "default": "flux",
                },
                "width": {
                    "type": "integer",
                    "description": "Image width in pixels (default: 1024)",
                    "default": 1024,
                },
                "height": {
                    "type": "integer",
                    "description": "Image height in pixels (default: 1024)",
                    "default": 1024,
                },
            },
            "required": ["prompt"],
        }

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Execute image generation

        Returns:
            Dict[str, Any]: Generated image data or error message
        """
        from ..client import AsyncClient

        prompt = arguments.get("prompt", "")
        model = arguments.get("model", "flux")
        width = arguments.get("width", 1024)
        height = arguments.get("height", 1024)

        if not prompt:
            return {"error": "Prompt parameter is required"}

        try:
            # Generate image using gpt4free client
            client = AsyncClient()

            response = await client.images.generate(
                model=model, prompt=prompt, width=width, height=height
            )

            # Get the image data with proper validation
            if not response:
                return {"error": "Image generation failed: No response from provider"}

            if not hasattr(response, "data") or not response.data:
                return {"error": "Image generation failed: No image data in response"}

            if len(response.data) == 0:
                return {"error": "Image generation failed: Empty image data array"}

            image_data = response.data[0]

            # Check if image_data has url attribute
            if not hasattr(image_data, "url"):
                return {"error": "Image generation failed: No URL in image data"}

            image_url = image_data.url
            if not isinstance(image_url, str):
                return {"error": "Image generation failed: No URL in image data"}

            template = 'Display the image using this template: <a href="{image}" data-width="{width}" data-height="{height}"><img src="{image}" alt="{prompt}"></a>'

            # Return result based on URL type
            if image_url.startswith("data:"):
                return {
                    "prompt": prompt,
                    "model": model,
                    "width": width,
                    "height": height,
                    "image": image_url,
                    "template": template,
                }
            else:
                if arguments.get("origin") and image_url.startswith("/media/"):
                    image_url = f"{arguments.get('origin')}{image_url}"
                return {
                    "prompt": prompt,
                    "model": model,
                    "width": width,
                    "height": height,
                    "image_url": image_url,
                    "template": template,
                }

        except Exception as e:
            return {"error": f"Image generation failed: {str(e)}"}


class MarkItDownTool(MCPTool):
    """MarkItDown tool for converting URLs to markdown format"""

    @property
    def description(self) -> str:
        return "Convert a URL to markdown format using MarkItDown. Supports HTTP/HTTPS URLs and returns formatted markdown content."

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "The URL to convert to markdown format (must be HTTP/HTTPS)",
                },
                "max_content_length": {
                    "type": "integer",
                    "description": "Maximum content length for processing (default: 10000)",
                    "default": 10000,
                },
            },
            "required": ["url"],
        }

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Execute MarkItDown conversion

        Returns:
            Dict[str, Any]: Markdown content or error message
        """
        try:
            from ..integration.markitdown import MarkItDown
        except ImportError as e:
            return {"error": f"MarkItDown is not installed: {str(e)}"}

        url = arguments.get("url", "")
        max_content_length = arguments.get("max_content_length", 10000)

        if not url:
            return {"error": "URL parameter is required"}

        # Validate URL format
        if not url.startswith(("http://", "https://")):
            return {"error": "URL must start with http:// or https://"}

        try:
            # Initialize MarkItDown
            md = MarkItDown()

            # Loads the page and converts it: not on the event loop.
            result = await asyncio.to_thread(md.convert_url, url)
            text = result.text_content
            if inspect.isawaitable(text):
                text = await text
            if not text:
                return {"error": "Failed to convert URL to markdown"}

            # Truncate if content exceeds max length
            truncated = len(text) > max_content_length
            if truncated:
                text = text[:max_content_length] + "\n\n[Content truncated...]"

            return {
                "url": url,
                "markdown_content": text,
                "content_length": len(text),
                "truncated": truncated,
            }

        except Exception as e:
            return {"error": f"MarkItDown conversion failed: {str(e)}"}


class TextToAudioTool(MCPTool):
    """TextToAudio tool for generating audio from text prompts using Pollinations AI"""

    @property
    def description(self) -> str:
        return "Generate an audio URL from a text prompt using Pollinations AI text-to-speech service. Returns a direct URL to the generated audio file."

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "The text prompt to the audio model (example: 'Read this: Hello, world!')",
                },
                "voice": {
                    "type": "string",
                    "description": "Voice option for text-to-speech (default: 'alloy')",
                    "default": "alloy",
                },
                "url_encode": {
                    "type": "boolean",
                    "description": "Whether to URL-encode the prompt text (default: True)",
                    "default": True,
                },
            },
            "required": ["prompt"],
        }

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Execute text-to-speech conversion

        Returns:
            Dict[str, Any]: Audio URL or error message
        """
        prompt = arguments.get("prompt", "")
        voice = arguments.get("voice", "alloy")
        url_encode = arguments.get("url_encode", True)

        if not prompt:
            return {"error": "Prompt parameter is required"}

        # Validate prompt length (reasonable limit for text-to-speech)
        if len(prompt) > 10000:
            return {"error": "Prompt is too long (max 10000 characters)"}

        try:
            # Prepare the prompt for URL
            if url_encode:
                encoded_prompt = urllib.parse.quote(prompt)
            else:
                encoded_prompt = prompt.replace(" ", "%20")  # Basic space encoding

            # Construct the Pollinations AI text-to-speech URL
            audio_url = f"/backend-api/v2/synthesize/Gemini?text={encoded_prompt}"

            if arguments.get("origin"):
                audio_url = f"{arguments.get('origin')}{audio_url}"
                async with ClientSession() as session:
                    async with session.get(audio_url, max_redirects=0) as resp:
                        audio_url = str(resp.url)

            template = (
                'Play the audio using this template: <audio controls src="{audio_url}">'
            )

            return {
                "prompt": prompt,
                "voice": voice,
                "audio_url": audio_url,
                "template": template,
            }

        except Exception as e:
            return {"error": f"Text-to-speech URL generation failed: {str(e)}"}


class PythonExecuteTool(MCPTool):
    """Safe Python code execution tool with whitelisted module imports.

    Executes the supplied code snippet inside a restricted sandbox where only
    a curated list of modules may be imported and file-system access is limited
    to the workspace directory.  The value assigned to the ``result``
    variable (if any) is returned along with captured stdout/stderr.
    """

    @property
    def description(self) -> str:
        return (
            "Execute a Python code snippet safely. Only whitelisted modules may "
            "be imported (math, json, re, datetime, asyncio, aiohttp, g4f, …). "
            "File access is restricted to the workspace directory. "
            "Assign the value you want back to a variable named 'result'. "
            "Returns stdout, stderr, and the value of 'result'."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Python code to execute in the safe sandbox",
                },
                "allowed_extra_modules": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Optional list of additional module names to allow "
                        "beyond the default whitelist (ignored in safe mode)"
                    ),
                },
                "timeout": {
                    "type": "number",
                    "description": (
                        "Wall-clock seconds to allow before aborting execution "
                        f"(max {30.0}s; ignored in safe mode)"
                    ),
                },
                "allow_network": {
                    "type": "boolean",
                    "description": "Allow network modules (aiohttp/requests/urllib/g4f). Default false in safe mode.",
                },
                "max_depth": {
                    "type": "integer",
                    "description": (
                        "Maximum Python call-stack depth inside the sandbox "
                        f"(max {500}; ignored in safe mode)"
                    ),
                },
            },
            "required": ["code"],
        }

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        from .pa_provider import (
            execute_safe_code,
            SAFE_MODULES,
            MAX_EXEC_TIMEOUT,
            MAX_RECURSION_DEPTH,
        )

        code = arguments.get("code", "")
        if not code:
            return {"error": "code parameter is required"}

        from .sandbox import _env_flag
        env_network = _env_flag("G4F_SANDBOX_ALLOW_NETWORK")
        if self.safe_mode:
            # In safe mode the caller cannot override any security parameters;
            # network modules are off unless the operator opted in via env.
            allowed = SAFE_MODULES
            timeout = MAX_EXEC_TIMEOUT
            max_depth = MAX_RECURSION_DEPTH
            allow_network = env_network is True
        else:
            allow_network = bool(arguments.get("allow_network", True))
            if env_network is False:
                allow_network = False
            extra_names = arguments.get("allowed_extra_modules") or []
            allowed = SAFE_MODULES | frozenset(extra_names)
            # Allow callers to reduce (but not exceed) the defaults
            requested_timeout = arguments.get("timeout")
            if requested_timeout is not None:
                try:
                    timeout = min(float(requested_timeout), MAX_EXEC_TIMEOUT)
                except (TypeError, ValueError):
                    return {"error": "timeout must be a number"}
            else:
                timeout = MAX_EXEC_TIMEOUT
            requested_depth = arguments.get("max_depth")
            if requested_depth is not None:
                try:
                    max_depth = min(int(requested_depth), MAX_RECURSION_DEPTH)
                except (TypeError, ValueError):
                    return {"error": "max_depth must be an integer"}
            else:
                max_depth = MAX_RECURSION_DEPTH

        try:
            # Waits for the snippet, up to the timeout: not on the event loop.
            exec_result = await asyncio.to_thread(
                execute_safe_code,
                code,
                allowed_modules=allowed,
                timeout=timeout,
                max_depth=max_depth,
                allow_network=allow_network,
            )
            return exec_result.to_dict()
        except Exception as exc:
            return {"error": f"Execution error: {exc}"}


#: Maximum wall-clock seconds a single shell command may run.
SHELL_MAX_TIMEOUT = 60.0
#: Default wall-clock seconds before a shell command is killed.
SHELL_DEFAULT_TIMEOUT = 30.0
#: Maximum characters kept from shell stdout / stderr each.
SHELL_MAX_OUTPUT = 40_000


async def _kill_process_tree(process: asyncio.subprocess.Process) -> None:
    """Kill a shell command started with start_new_session, children included.

    Killing only the shell leaves e.g. ``sleep`` running: it keeps the output
    pipes open, so waiting for the process would block until it exits.
    """
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
    except (OSError, ProcessLookupError):
        pass
    try:
        await asyncio.wait_for(process.wait(), timeout=5)
    except (asyncio.TimeoutError, OSError):
        pass


class ShellExecuteTool(MCPTool):
    """Shell / terminal command execution tool.

    Runs a shell command on the host and returns stdout, stderr and the exit
    code. When safe mode is active, the server does not register this tool,
    and execution is refused as a second line of defense.
    """

    @property
    def description(self) -> str:
        return (
            "Execute a shell/terminal command and return stdout, stderr and "
            "the exit code. The working directory defaults to the workspace "
            "directory. The tool is disabled automatically when safe mode "
            "is active."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The shell/terminal command to execute",
                },
                "cwd": {
                    "type": "string",
                    "description": (
                        "Optional working directory, relative to the "
                        "workspace directory (default: workspace root)"
                    ),
                },
                "timeout": {
                    "type": "number",
                    "description": (
                        "Wall-clock seconds to allow before the command is "
                        f"killed (max {SHELL_MAX_TIMEOUT:.0f}s; "
                        f"default {SHELL_DEFAULT_TIMEOUT:.0f}s)"
                    ),
                },
                "allow_network": {
                    "type": "boolean",
                    "description": "Allow network access (default true unless G4F_SANDBOX_ALLOW_NETWORK=0; false uses a network namespace when available)",
                },
                "memory_mb": {
                    "type": "integer",
                    "description": "Memory limit in MiB (can only lower the operator ceiling, default 512)",
                },
            },
            "required": ["command"],
        }

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        from .pa_provider import get_workspace_dir

        if self.safe_mode:
            return {
                "error": (
                    "shell_execute is disabled in safe mode "
                    "(sandboxed environment detected)"
                )
            }

        command = arguments.get("command", "")
        if not command or not str(command).strip():
            return {"error": "command parameter is required"}

        timeout = SHELL_DEFAULT_TIMEOUT
        requested_timeout = arguments.get("timeout")
        if requested_timeout is not None:
            try:
                timeout = min(max(float(requested_timeout), 0.1), SHELL_MAX_TIMEOUT)
            except (TypeError, ValueError):
                return {"error": "timeout must be a number"}

        # Resolve the working directory inside the workspace
        workspace = get_workspace_dir().resolve()
        cwd = workspace
        rel_cwd = arguments.get("cwd")
        if rel_cwd:
            candidate = (workspace / str(rel_cwd)).resolve()
            if candidate != workspace and workspace not in candidate.parents:
                return {"error": "Access outside the workspace is not allowed"}
            if not candidate.is_dir():
                return {"error": f"Directory not found: {rel_cwd}"}
            cwd = candidate

        from .sandbox import SandboxLimits, run_sandboxed_shell

        memory_mb = arguments.get("memory_mb")
        try:
            memory_mb = int(memory_mb) if memory_mb is not None else None
        except (TypeError, ValueError):
            return {"error": "memory_mb must be an integer"}
        limits = SandboxLimits.from_env(
            timeout=timeout,
            allow_network=arguments.get("allow_network"),
            memory_mb=memory_mb,
            max_output_bytes=SHELL_MAX_OUTPUT,
        )
        return await run_sandboxed_shell(str(command), str(cwd), limits)

#: Maximum wall-clock seconds a Pollinations site deploy may run.
POLLI_MAX_TIMEOUT = 900.0
#: Default wall-clock seconds before a Pollinations site deploy is killed.
POLLI_DEFAULT_TIMEOUT = 300.0
#: Maximum characters kept from polli stdout / stderr each.
POLLI_MAX_OUTPUT = 40_000


def _truncate_output(text: str, limit: int = POLLI_MAX_OUTPUT) -> str:
    if len(text) <= limit:
        return text
    omitted = len(text) - limit
    return text[:limit] + f"\n… [{omitted} characters truncated]"


class PolliPublishAppTool(MCPTool):
    """Publish a static app from the workspace with the Pollinations CLI.

    Wraps ``polli sites deploy <dir> --name <name>`` so agents can publish a
    built app from the workspace without using the general shell tool. The
    folder must live inside the workspace and contain an ``index.html``.
    """

    @property
    def description(self) -> str:
        return (
            "Publish a static app/website from a folder inside the workspace "
            "to https://<name>.pollinations.app using the Pollinations CLI. "
            "The folder must contain an index.html. Requires the 'polli' CLI "
            "to be installed and authenticated (run 'polli auth login'). "
            "Returns the public site URL; publishing the same name replaces "
            "the existing site."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": (
                        "Site name: 3-32 lowercase letters, digits and hyphens, "
                        "starting with a letter"
                    ),
                },
                "path": {
                    "type": "string",
                    "description": (
                        "Folder to publish, relative to the workspace root "
                        "(default: the workspace root)"
                    ),
                    "default": ".",
                },
                "verify": {
                    "type": "boolean",
                    "description": (
                        "Check every published file against the local build "
                        "after deploying (default: false)"
                    ),
                    "default": False,
                },
                "timeout": {
                    "type": "number",
                    "description": (
                        "Wall-clock seconds to allow before the deploy is "
                        f"killed (max {POLLI_MAX_TIMEOUT:.0f}s; "
                        f"default {POLLI_DEFAULT_TIMEOUT:.0f}s)"
                    ),
                },
            },
            "required": ["name"],
        }

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        from .pa_provider import get_workspace_dir

        name = str(arguments.get("name", "") or "").strip()
        if not name:
            return {"error": "name parameter is required"}
        if not re.fullmatch(r"[a-z][a-z0-9-]{2,31}", name):
            return {
                "error": (
                    "Invalid site name. Use 3-32 lowercase letters, digits and "
                    "hyphens, starting with a letter."
                )
            }

        rel_path = str(arguments.get("path", ".") or ".").strip() or "."
        workspace = get_workspace_dir().resolve()
        try:
            target = (workspace / rel_path).resolve()
            target.relative_to(workspace)
        except (ValueError, OSError):
            return {"error": "Access outside the workspace is not allowed"}
        if not target.is_dir():
            return {"error": f"Directory not found: {rel_path}"}
        if not (target / "index.html").is_file():
            return {
                "error": (
                    f"No index.html found in {rel_path!r}. Publish a folder "
                    "that contains the built app entry point."
                )
            }

        polli_bin = os.environ.get("POLLI_BIN", "").strip() or shutil.which("polli")
        if not polli_bin:
            return {
                "error": (
                    "The 'polli' CLI was not found. Install it with "
                    "'npm i -g @pollinations/cli@latest' and run "
                    "'polli auth login'."
                )
            }

        timeout = POLLI_DEFAULT_TIMEOUT
        requested_timeout = arguments.get("timeout")
        if requested_timeout is not None:
            try:
                timeout = min(
                    max(float(requested_timeout), 0.1), POLLI_MAX_TIMEOUT
                )
            except (TypeError, ValueError):
                return {"error": "timeout must be a number"}

        verify = bool(arguments.get("verify", False))
        command = [
            polli_bin,
            "--json",
            "sites",
            "deploy",
            str(target),
            "--name",
            name,
        ]
        if verify:
            command.append("--verify")

        try:
            process = await asyncio.create_subprocess_exec(
                *command,
                cwd=str(target),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                stdin=asyncio.subprocess.DEVNULL,
            )
        except (OSError, ValueError) as exc:
            return {"error": f"Failed to start polli: {exc}"}

        try:
            stdout, stderr = await asyncio.wait_for(
                process.communicate(), timeout=timeout
            )
        except asyncio.TimeoutError:
            try:
                process.kill()
                await process.wait()
            except OSError:
                pass
            return {
                "error": (
                    f"polli sites deploy timed out after {timeout:g}s "
                    "and was killed"
                ),
                "name": name,
                "path": rel_path,
                "timed_out": True,
            }
        except Exception as exc:
            try:
                process.kill()
                await process.wait()
            except OSError:
                pass
            return {"error": f"polli sites deploy failed: {exc}"}

        stdout_text = _truncate_output(
            (stdout or b"").decode("utf-8", errors="replace")
        )
        stderr_text = _truncate_output(
            (stderr or b"").decode("utf-8", errors="replace")
        )

        site: Any = None
        if stdout_text.strip():
            try:
                site = json.loads(stdout_text)
            except (json.JSONDecodeError, ValueError):
                site = None

        result: Dict[str, Any] = {
            "name": name,
            "path": rel_path,
            "verified": verify,
            "exit_code": process.returncode,
        }
        if isinstance(site, dict):
            result["site"] = site
            if site.get("url"):
                result["url"] = site["url"]
        elif stdout_text.strip():
            result["stdout"] = stdout_text
        if stderr_text.strip():
            result["stderr"] = stderr_text

        if process.returncode != 0:
            result["error"] = (
                stderr_text.strip()
                or (stdout_text.strip() if not isinstance(site, dict) else "")
                or f"polli exited with code {process.returncode}"
            )
            if "auth" in result["error"].lower():
                result["error"] += " (run `polli auth login` and retry)"
        return result


class FileReadTool(MCPTool):
    """Read a file from the workspace directory."""

    @property
    def description(self) -> str:
        return (
            "Read the text content of a file inside the workspace directory. "
            "Provide a relative path from the workspace root. "
            "Optionally specify startLine and endLine (1-based) to read only a range of lines."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path to the file inside the workspace",
                },
                "startLine": {
                    "type": "number",
                    "description": "The line number to start reading from, 1-based. If omitted, reads from the beginning.",
                },
                "endLine": {
                    "type": "number",
                    "description": "The inclusive line number to end reading at, 1-based. If omitted, reads to the end of file.",
                },
            },
            "required": ["path"],
        }

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        from .pa_provider import resolve_workspace_path

        rel_path = arguments.get("path", "")
        if not rel_path:
            return {"error": "path parameter is required"}

        start_line = arguments.get("startLine")
        end_line = arguments.get("endLine")

        if start_line is not None:
            try:
                start_line = int(start_line)
            except (TypeError, ValueError):
                return {"error": "startLine must be a number"}
            if start_line < 1:
                return {"error": "startLine must be >= 1"}

        if end_line is not None:
            try:
                end_line = int(end_line)
            except (TypeError, ValueError):
                return {"error": "endLine must be a number"}
            if start_line is not None and end_line < start_line:
                return {"error": "endLine must be >= startLine"}

        user_id = arguments.get("user_id")
        workspace_secret = arguments.get("workspace_secret")
        try:
            target, workspace = resolve_workspace_path(
                rel_path, user_id=user_id, workspace_secret=workspace_secret, for_write=False
            )
            if not str(target).startswith(str(workspace)):
                return {"error": "Access outside the workspace is not allowed"}
            if not target.exists():
                return {"error": f"File not found: {rel_path}"}
            if not target.is_file():
                return {"error": f"Path is not a file: {rel_path}"}

            if start_line is not None or end_line is not None:
                text = target.read_text(encoding="utf-8")
                if target.suffix.lower() == ".har":
                    text = sanitize_har_text(text)
                lines = text.splitlines(True)
                total_lines = len(lines)
                s = (start_line - 1) if start_line is not None else 0
                e = end_line if end_line is not None else total_lines
                s = max(0, min(s, total_lines))
                e = max(s, min(e, total_lines))
                content = "".join(lines[s:e])
                return {
                    "path": rel_path,
                    "content": content,
                    "size": len(content),
                    "startLine": s + 1,
                    "endLine": e,
                    "totalLines": total_lines,
                }

            content = target.read_text(encoding="utf-8")
            if target.suffix.lower() == ".har":
                content = sanitize_har_text(content)
            return {
                "path": rel_path,
                "content": content,
                "size": len(content),
            }
        except Exception as exc:
            return {"error": f"Read failed: {exc}"}


class FileListTool(MCPTool):
    """List files and directories inside the workspace directory."""

    @property
    def description(self) -> str:
        return (
            "List files and directories inside the workspace directory. "
            "Optionally provide a subdirectory path relative to the workspace root. "
            "Returns names, types, and sizes."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": (
                        "Relative path to a subdirectory inside the workspace "
                        "(default: workspace root)"
                    ),
                    "default": "",
                },
                "recursive": {
                    "type": "boolean",
                    "description": "If true, list files recursively (default: false)",
                    "default": False,
                },
            },
            "required": [],
        }

    def _list(
        self, target: "Path", workspace: "Path", recursive: bool
    ) -> Tuple[List[Dict[str, Any]], int]:
        """The entries of a folder and the number of unreadable ones."""
        if recursive:
            # Dependency folders are listed, their content is not.
            paths = [
                os.path.join(dirpath, name)
                for dirpath, _, filenames in self.walk_files(target)
                for name in [*filenames, *self._folders(dirpath)]
            ]
        else:
            paths = [str(entry) for entry in target.iterdir()]
        entries: List[Dict[str, Any]] = []
        skipped = 0
        for path in sorted(map(Path, paths)):
            try:
                rel = str(path.relative_to(workspace))
                if self.is_hidden_file(rel):
                    continue
                if self.safe_mode and target == workspace:
                    if path.name != "pa-providers" and (
                        not path.is_file() or path.suffix.lower() != ".md"
                    ):
                        continue
                is_file = path.is_file()
                info: Dict[str, Any] = {
                    "path": rel,
                    "type": "file" if is_file else "directory",
                }
                if is_file:
                    info["size"] = path.stat().st_size
                entries.append(info)
            except Exception:
                skipped += 1
        return entries, skipped

    @staticmethod
    def _folders(dirpath: str) -> List[str]:
        with os.scandir(dirpath) as entries:
            return [entry.name for entry in entries if entry.is_dir()]

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        from .pa_provider import get_workspace_dir, get_secret_workspace_dir

        rel_path = arguments.get("path", "") or ""
        recursive = bool(arguments.get("recursive", False))

        user_id = arguments.get("user_id")
        workspace_secret = arguments.get("workspace_secret")
        root = get_workspace_dir().resolve()
        if workspace_secret and user_id:
            workspace = get_secret_workspace_dir(user_id, workspace_secret).resolve()
        else:
            workspace = root
        try:
            target = (workspace / rel_path).resolve() if rel_path else workspace
            if not str(target).startswith(str(workspace)):
                return {"error": "Access outside the workspace is not allowed"}
            if not target.exists():
                return {"error": f"Directory not found: {rel_path or '/'}"}
            if not target.is_dir():
                return {"error": f"Path is not a directory: {rel_path}"}
            entries, skipped = await asyncio.to_thread(
                self._list, target, workspace, recursive
            )
            result: Dict[str, Any] = {
                "workspace": "" if self.safe_mode else str(workspace),
                "path": rel_path or "/",
                "entries": entries,
                "count": len(entries),
            }
            if skipped:
                result["skipped"] = skipped
            return result
        except Exception as exc:
            return {"error": f"List failed: {exc}"}


class FileDeleteTool(MCPTool):
    """Delete a file from the workspace directory."""

    @property
    def description(self) -> str:
        return (
            "Delete a file from the workspace directory. "
            "Provide a relative path from the workspace root. "
            "Only files can be deleted; directories are not removed."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path to the file inside the workspace",
                }
            },
            "required": ["path"],
        }

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        from .pa_provider import resolve_workspace_path

        rel_path = arguments.get("path", "")
        if not rel_path:
            return {"error": "path parameter is required"}

        user_id = arguments.get("user_id")
        workspace_secret = arguments.get("workspace_secret")
        try:
            target, workspace = resolve_workspace_path(
                rel_path, user_id=user_id, workspace_secret=workspace_secret, for_write=True
            )
            if not str(target).startswith(str(workspace)):
                return {"error": "Access outside the workspace is not allowed"}
            if not target.exists():
                return {"error": f"File not found: {rel_path}"}
            if not target.is_file():
                return {
                    "error": f"Path is not a file (directories cannot be deleted): {rel_path}"
                }
            target.unlink()
            return {"path": rel_path, "deleted": True}
        except Exception as exc:
            return {"error": f"Delete failed: {exc}"}


class CreateDirectoryTool(MCPTool):
    """Create a directory (and all parents) inside the workspace directory."""

    @property
    def description(self) -> str:
        return (
            "Create a new directory structure in the workspace. "
            "Will recursively create all directories in the path, like mkdir -p. "
            "You do not need to use this tool before using create_file, that tool will automatically create the needed directories."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "dirPath": {
                    "type": "string",
                    "description": "Relative path to the directory to create inside the workspace",
                }
            },
            "required": ["dirPath"],
        }

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        from .pa_provider import resolve_workspace_path

        rel_path = arguments.get("dirPath", "")
        if not rel_path:
            return {"error": "dirPath parameter is required"}

        user_id = arguments.get("user_id")
        workspace_secret = arguments.get("workspace_secret")
        try:
            target, workspace = resolve_workspace_path(
                rel_path, user_id=user_id, workspace_secret=workspace_secret, for_write=True
            )
            if not str(target).startswith(str(workspace)):
                return {"error": "Access outside the workspace is not allowed"}
            target.mkdir(parents=True, exist_ok=True)
            return {"dirPath": rel_path, "created": True}
        except Exception as exc:
            return {"error": f"Create directory failed: {exc}"}


class CreateFileTool(MCPTool):
    """Create a new file inside the workspace directory."""

    @property
    def description(self) -> str:
        return (
            "Create a new file in the workspace with the specified content. "
            "The directory will be created if it does not already exist. "
            "Never use this tool to edit a file that already exists."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "filePath": {
                    "type": "string",
                    "description": "Relative path to the file to create inside the workspace",
                },
                "content": {
                    "type": "string",
                    "description": "The content to write to the file",
                },
            },
            "required": ["filePath", "content"],
        }

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        from .pa_provider import resolve_workspace_path

        rel_path = arguments.get("filePath", "")
        content = arguments.get("content")

        if not rel_path:
            return {"error": "filePath parameter is required"}
        if content is None:
            return {"error": "content parameter is required"}

        user_id = arguments.get("user_id")
        workspace_secret = arguments.get("workspace_secret")
        try:
            target, workspace = resolve_workspace_path(
                rel_path, user_id=user_id, workspace_secret=workspace_secret, for_write=True
            )
            if not str(target).startswith(str(workspace)):
                return {"error": "Access outside the workspace is not allowed"}
            if target.exists():
                return {
                    "error": f"File already exists: {rel_path}. Use FileWriteTool to overwrite."
                }
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            result: Dict[str, Any] = {
                "filePath": rel_path,
                "created": True,
                "size": len(content),
            }
            origin = arguments.get("origin")
            if origin:
                result["url"] = f"{origin}/pa/files/{rel_path}"
            return result
        except Exception as exc:
            return {"error": f"Create file failed: {exc}"}


class FileWriteTool(MCPTool):
    """Write (or create) a file inside the workspace directory."""

    @property
    def description(self) -> str:
        return (
            "Write text content to a file inside the workspace directory. "
            "Creates parent directories as needed. Overwrites the file if it already exists. "
            "Provide a relative path from the workspace root and the content to write."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path to the file inside the workspace",
                },
                "content": {
                    "type": "string",
                    "description": "Text content to write to the file",
                },
                "append": {
                    "type": "boolean",
                    "description": "If true, append to existing file instead of overwriting (default: false)",
                    "default": False,
                },
            },
            "required": ["path", "content"],
        }

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        from .pa_provider import resolve_workspace_path

        rel_path = arguments.get("path", "")
        content = arguments.get("content")
        append = bool(arguments.get("append", False))

        if not rel_path:
            return {"error": "path parameter is required"}
        if content is None:
            return {"error": "content parameter is required"}

        user_id = arguments.get("user_id")
        workspace_secret = arguments.get("workspace_secret")
        try:
            target, workspace = resolve_workspace_path(
                rel_path, user_id=user_id, workspace_secret=workspace_secret, for_write=True
            )
            if not str(target).startswith(str(workspace)):
                return {"error": "Access outside the workspace is not allowed"}
            target.parent.mkdir(parents=True, exist_ok=True)
            if append:
                with open(target, "a", encoding="utf-8") as f:
                    f.write(content)
            else:
                target.write_text(content, encoding="utf-8")
            result: Dict[str, Any] = {
                "path": rel_path,
                "size": len(content),
                "appended": append,
            }
            origin = arguments.get("origin")
            if origin:
                result["url"] = f"{origin}/pa/files/{rel_path}"
            return result
        except Exception as exc:
            return {"error": f"Write failed: {exc}"}


class ReplaceStringInFileTool(MCPTool):
    """Replace an exact string in a file inside the workspace directory."""

    @property
    def description(self) -> str:
        return (
            "Replace an exact string in a file inside the workspace directory. "
            "Provide the relative file path, the exact old string, and the new string. "
            "Only the first occurrence is replaced. Returns whether a replacement was made."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "filePath": {
                    "type": "string",
                    "description": "Relative path to the file inside the workspace",
                },
                "oldString": {
                    "type": "string",
                    "description": "The exact text to replace. Must uniquely identify one location.",
                },
                "newString": {
                    "type": "string",
                    "description": "The text to replace oldString with.",
                },
            },
            "required": ["filePath", "oldString", "newString"],
        }

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        from .pa_provider import resolve_workspace_path

        rel_path = arguments.get("filePath", "")
        old_string = arguments.get("oldString")
        new_string = arguments.get("newString")

        if not rel_path:
            return {"error": "filePath parameter is required"}
        if not old_string:
            return {"error": "oldString parameter is required"}
        if new_string is None:
            return {"error": "newString parameter is required"}

        user_id = arguments.get("user_id")
        workspace_secret = arguments.get("workspace_secret")
        try:
            target, workspace = resolve_workspace_path(
                rel_path, user_id=user_id, workspace_secret=workspace_secret, for_write=False
            )
            if not str(target).startswith(str(workspace)):
                return {"error": "Access outside the workspace is not allowed"}
            if not target.exists():
                return {"error": f"File not found: {rel_path}"}
            if not target.is_file():
                return {"error": f"Path is not a file: {rel_path}"}

            # Bytes: text mode would rewrite Windows line endings.
            content = target.read_bytes().decode("utf-8")
            if "\r\n" in content and content.count("\r\n") == content.count("\n"):
                # file_read returns plain newlines, so the strings have them too.
                old_string = re.sub(r"\r?\n", "\r\n", old_string)
                new_string = re.sub(r"\r?\n", "\r\n", new_string)
            if old_string not in content:
                return {
                    "error": "oldString not found in file. Include more surrounding context to uniquely identify the location."
                }

            new_content = content.replace(old_string, new_string, 1)
            target.write_bytes(new_content.encode("utf-8"))
            return {
                "filePath": rel_path,
                "replaced": True,
                "size": len(new_content),
            }
        except Exception as exc:
            return {"error": f"Replace failed: {exc}"}


class FetchWebpageTool(MCPTool):
    """Fetch and return the main content from one or more web pages."""

    @property
    def description(self) -> str:
        return (
            "Fetches the main content from web pages. Useful for summarizing or analyzing webpage content. "
            "Provide one or more URLs and a query describing what content to find."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "urls": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "An array of URLs to fetch content from.",
                },
                "query": {
                    "type": "string",
                    "description": "The query to search for in the web page's content.",
                },
                "max_words": {
                    "type": "integer",
                    "description": "Maximum number of words to extract per page (default: 1000)",
                    "default": 1000,
                },
            },
            "required": ["urls", "query"],
        }

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        from ..tools.fetch_and_scrape import fetch_and_scrape

        urls = arguments.get("urls", [])
        query = arguments.get("query", "")
        max_words = int(arguments.get("max_words", 1000))

        if not urls:
            return {"error": "urls parameter is required"}
        if not query:
            return {"error": "query parameter is required"}

        limit = asyncio.Semaphore(5)
        async with ClientSession() as session:

            async def fetch(url: str) -> Dict[str, Any]:
                try:
                    async with limit:
                        content = await fetch_and_scrape(
                            session=session,
                            url=url,
                            max_words=max_words,
                            add_metadata=True,
                        )
                    return {
                        "url": url,
                        "content": content or "",
                        "word_count": len((content or "").split()),
                    }
                except Exception as exc:
                    return {"url": url, "error": str(exc)}

            results = await asyncio.gather(*[fetch(url) for url in urls])

        return {"query": query, "results": list(results)}


#: Directories that recursive workspace searches never descend into.  They
#: are dependency, cache, and tool directories that can contain hundreds of
#: thousands of files without holding anything a workspace search looks for.
#: Walking them made ``file_search_glob`` take minutes on large workspaces.
SKIP_SCAN_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "__pycache__",
        "node_modules",
        ".venv",
        "venv",
        "site-packages",
        ".toolchain",
        ".cache",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
    }
)

#: Maximum wall-clock seconds a single workspace glob search may run before
#: returning the matches found so far.  Prevents an MCP call from hanging on
#: very large trees (for example a 20 GB media directory).
GLOB_SEARCH_TIMEOUT = 10.0
#: The same for a text search, which has to read the files.
GREP_SEARCH_TIMEOUT = 30.0
#: Longest line a text search returns.
GREP_MAX_LINE = 2000

_GLOB_META = re.compile(r"[*?[]")


def _static_glob_prefix(pattern: str) -> str:
    """Return the leading, glob-free directory part of *pattern*.

    ``src/**/*.py`` has the prefix ``src`` so the walk can start there instead
    of at the workspace root.  Returns ``""`` when the pattern starts with a
    wildcard (for example ``**/*.py``).
    """
    prefix = []
    for part in pattern.replace("\\", "/").split("/"):
        if not part:
            continue
        if _GLOB_META.search(part):
            break
        prefix.append(part)
    return "/".join(prefix)


def _glob_regex(pattern: str) -> "re.Pattern[str]":
    """A glob for relative paths, where "**/" also stands for no folder.

    Plain fnmatch needs a "/" for it, so "**/*.py" missed the files in the
    top folder.
    """
    folders = "\ue000"  # A private character that translate() keeps as it is.
    pattern = pattern.replace("\\", "/").removeprefix("./").replace("**/", folders)
    return re.compile(
        fnmatch.translate(os.path.normcase(pattern)).replace(folders, "(?:.*/)?")
    )


class FileSearchGlobTool(MCPTool):
    """Search for files in the workspace by glob pattern."""

    @property
    def description(self) -> str:
        return (
            "Search for files in the workspace by glob pattern. "
            "Returns the paths of matching files. "
            "Examples: **/*.py to match all Python files; src/** to match all files under src/."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Glob pattern to match file names or paths (e.g. '**/*.py', 'src/**')",
                },
                "maxResults": {
                    "type": "number",
                    "description": "The maximum number of results to return (default: 50)",
                    "default": 50,
                },
                "recursive": {
                    "type": "boolean",
                    "description": "If true, search subdirectories as well (default: true)",
                    "default": True,
                },
            },
            "required": ["query"],
        }

    def _search(
        self,
        workspace: "Path",
        pattern: str,
        max_results: int,
        recursive: bool = True,
    ) -> Dict[str, Any]:
        """Walk *workspace* and collect matching relative paths.

        Uses :func:`os.walk` (which does not ``stat`` regular files) and only
        stats the patterns that actually match.  The previous implementation
        called ``Path.is_file()`` on every entry, which is very slow on large
        or network-backed workspaces.
        """
        from pathlib import Path

        workspace = Path(workspace)
        matches = []
        scanned = 0

        start = workspace
        prefix = _static_glob_prefix(pattern)
        if prefix:
            candidate = (workspace / prefix).resolve()
            try:
                candidate.relative_to(workspace)
                if candidate.is_dir():
                    start = candidate
            except (ValueError, OSError):
                pass

        deadline = time.monotonic() + GLOB_SEARCH_TIMEOUT
        timed_out = False
        matcher = _glob_regex(pattern)

        for dirpath, _, filenames in self.walk_files(start):
            rel_dir = os.path.relpath(dirpath, workspace)
            for name in filenames:
                scanned += 1
                # Also honor the deadline inside very large flat directories.
                if scanned % 2048 == 0 and time.monotonic() >= deadline:
                    timed_out = True
                    break
                rel_str = (
                    name
                    if rel_dir == "."
                    else f"{rel_dir.replace(os.sep, '/')}/{name}"
                )
                if not (
                    matcher.match(os.path.normcase(rel_str).replace(os.sep, "/"))
                    or matcher.match(os.path.normcase(name))
                ):
                    continue
                if self.is_hidden_file(rel_str):
                    continue
                if not os.path.isfile(os.path.join(dirpath, name)):
                    continue
                matches.append(rel_str)
                if len(matches) >= max_results:
                    return self._result(
                        pattern, matches, scanned, timed_out=False
                    )

            if not recursive:
                break
            if time.monotonic() >= deadline:
                timed_out = True
                break

        return self._result(pattern, matches, scanned, timed_out)

    @staticmethod
    def _result(
        pattern: str,
        matches: List[str],
        scanned: int,
        timed_out: bool,
    ) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "pattern": pattern,
            "matches": matches,
            "count": len(matches),
        }
        if timed_out:
            result["truncated"] = True
            result["scanned"] = scanned
        return result

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        from .pa_provider import get_workspace_dir, get_secret_workspace_dir

        pattern = arguments.get("query", "")
        # Accept both the schema name and the snake_case variant used by some
        # clients; the latter used to be silently ignored.
        raw_max_results = arguments.get(
            "maxResults", arguments.get("max_results", 50)
        )
        try:
            max_results = int(raw_max_results)
        except (TypeError, ValueError):
            return {"error": "maxResults must be a number"}
        max_results = max(0, max_results)
        recursive = bool(arguments.get("recursive", True))

        if not pattern:
            return {"error": "query parameter is required"}
        if max_results == 0:
            return {"pattern": pattern, "matches": [], "count": 0}

        user_id = arguments.get("user_id")
        workspace_secret = arguments.get("workspace_secret")
        root = get_workspace_dir().resolve()
        workspace = get_secret_workspace_dir(user_id, workspace_secret).resolve() if (workspace_secret and user_id) else root
        try:
            # Filesystem walking is blocking: keep it off the event loop so the
            # MCP server can still answer other requests while it runs.
            return await asyncio.to_thread(
                self._search, workspace, pattern, max_results, recursive
            )
        except Exception as exc:
            return {"error": f"File search failed: {exc}"}


class GrepSearchTool(MCPTool):
    """Fast text search in workspace files."""

    @property
    def description(self) -> str:
        return (
            "Do a fast text search in the workspace files. "
            "Supports exact string or regex patterns. "
            "Use includePattern to restrict to specific file types. "
            "Returns matching file paths and line snippets."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The pattern to search for. Use regex alternation (e.g. 'word1|word2') for multiple words.",
                },
                "isRegexp": {
                    "type": "boolean",
                    "description": "Whether the pattern is a regular expression.",
                    "default": False,
                },
                "includePattern": {
                    "type": "string",
                    "description": "Glob pattern to filter which files to search (e.g. '**/*.py').",
                },
                "maxResults": {
                    "type": "number",
                    "description": "Maximum number of matching lines to return (default: 100)",
                    "default": 100,
                },
            },
            "required": ["query", "isRegexp"],
        }

    def _search(
        self,
        workspace: "Path",
        pattern: str,
        compiled: "Optional[re.Pattern[str]]",
        include_pattern: Optional[str],
        max_results: int,
    ) -> Dict[str, Any]:
        needle = pattern.lower()
        included = _glob_regex(include_pattern) if include_pattern else None
        matches: List[Dict[str, Any]] = []
        deadline = time.monotonic() + GREP_SEARCH_TIMEOUT
        timed_out = False
        for dirpath, _, filenames in self.walk_files(workspace):
            for name in filenames:
                if len(matches) >= max_results:
                    break
                if time.monotonic() >= deadline:
                    timed_out = True
                    break
                path = Path(dirpath, name)
                rel_str = path.relative_to(workspace).as_posix()
                if self.is_hidden_file(rel_str):
                    continue
                if included and not included.match(os.path.normcase(rel_str).replace(os.sep, "/")):
                    continue
                for lineno, line in self._matching_lines(path, needle, compiled):
                    if len(line) > GREP_MAX_LINE:
                        # E.g. a minified script: all of it is one line.
                        line = line[:GREP_MAX_LINE] + "…"
                    matches.append({"path": rel_str, "line": lineno, "text": line})
                    if len(matches) >= max_results:
                        break
            if timed_out or len(matches) >= max_results:
                break
        result: Dict[str, Any] = {
            "pattern": pattern, "matches": matches, "count": len(matches)
        }
        if timed_out:
            result["truncated"] = True
        return result

    @staticmethod
    def _matching_lines(
        path: "Path", needle: str, compiled: "Optional[re.Pattern[str]]"
    ) -> Iterator[Tuple[int, str]]:
        try:
            if not path.is_file():
                return
            data = path.read_bytes()
        except OSError:
            return
        if b"\0" in data[:8192]:
            return  # Not a text file.
        text = data.decode("utf-8", errors="ignore")
        if compiled is None and needle not in text.lower():
            return
        for lineno, line in enumerate(text.splitlines(), 1):
            if compiled.search(line) if compiled else needle in line.lower():
                yield lineno, line

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        from .pa_provider import get_workspace_dir, get_secret_workspace_dir

        pattern = arguments.get("query", "")
        is_regexp = bool(arguments.get("isRegexp", False))
        include_pattern = arguments.get("includePattern")
        try:
            max_results = int(arguments.get("maxResults", 100))
        except (TypeError, ValueError):
            return {"error": "maxResults must be a number"}

        if not pattern:
            return {"error": "query parameter is required"}

        user_id = arguments.get("user_id")
        workspace_secret = arguments.get("workspace_secret")
        root = get_workspace_dir().resolve()
        workspace = get_secret_workspace_dir(user_id, workspace_secret).resolve() if (workspace_secret and user_id) else root
        try:
            if is_regexp:
                try:
                    compiled = re.compile(pattern, re.IGNORECASE)
                except re.error as exc:
                    return {"error": f"Invalid regular expression: {exc}"}
            else:
                compiled = None

            # Reading a whole workspace takes a while: not on the event loop.
            return await asyncio.to_thread(
                self._search, workspace, pattern, compiled, include_pattern, max_results
            )
        except Exception as exc:
            return {"error": f"Grep search failed: {exc}"}


# ── GitHub authentication ──────────────────────────────────────────────

_GH_CLI_CACHE: Dict[str, Any] = {"token": None, "at": 0.0}
_GH_CLI_TTL = 300.0


def resolve_github_token(explicit: Optional[str] = None) -> Optional[str]:
    """GitHub token for the GitHub tools, looked up on every call so a login
    after the server started is picked up.

    Order: the token the server was created with, ``GITHUB_TOKEN`` /
    ``GH_TOKEN``, the GitHub CLI login (``gh auth token``), then g4f's own
    GitHub login (``g4f auth github-copilot``, the GitHub Copilot provider).
    """
    if explicit:
        return explicit
    for name in ("GITHUB_TOKEN", "GH_TOKEN"):
        value = os.environ.get(name, "").strip()
        if value:
            return value
    now = time.time()
    if now - _GH_CLI_CACHE["at"] > _GH_CLI_TTL:
        _GH_CLI_CACHE["at"] = now
        _GH_CLI_CACHE["token"] = None
        gh = shutil.which("gh")
        if gh:
            import subprocess
            try:
                done = subprocess.run([gh, "auth", "token"], capture_output=True,
                                      text=True, timeout=5)
                if done.returncode == 0 and done.stdout.strip():
                    _GH_CLI_CACHE["token"] = done.stdout.strip()
            except (OSError, subprocess.SubprocessError):
                pass
    if _GH_CLI_CACHE["token"]:
        return cast(str, _GH_CLI_CACHE["token"])
    try:
        from ..Provider.github.sharedTokenManager import SharedTokenManager
        path = SharedTokenManager.getInstance().getCredentialFilePath()
        if path and Path(path).is_file():
            token = json.loads(Path(path).read_text(encoding="utf-8")).get("access_token")
            if isinstance(token, str) and token:
                return token
    except Exception:
        pass
    return None


GITHUB_LOGIN_HINT = (
    "Sign in to GitHub: run `g4f auth github-copilot` or `gh auth login`, "
    "or set GITHUB_TOKEN."
)


def github_headers(token: Optional[str]) -> Dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def github_error(resp: Any, token: Optional[str]) -> Dict[str, Any]:
    """Readable error for a failed GitHub API response."""
    if resp.status == 401 or (resp.status in (401, 403, 422) and not token):
        return {"error": "GitHub code search needs a GitHub login. " + GITHUB_LOGIN_HINT}
    if resp.status in (403, 429):
        wait = resp.headers.get("Retry-After")
        reset = resp.headers.get("X-RateLimit-Reset")
        if not wait and reset and reset.isdigit():
            wait = str(max(0, int(reset) - int(time.time())))
        return {
            "error": "GitHub API rate limit exceeded."
            + (f" Retry in {wait}s." if wait else " Try again later."),
            **({"retry_after": int(wait)} if wait and wait.isdigit() else {}),
        }
    return {"error": f"GitHub API error: HTTP {resp.status}"}


class GithubRepoTool(MCPTool):
    """Search a GitHub repository for relevant source code snippets."""

    @property
    def description(self) -> str:
        return (
            "Searches a GitHub repository for relevant source code snippets. "
            "Only use this tool if the user is clearly asking for code from a specific GitHub repository. "
            "Do not use for repos the user has open locally."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "repo": {
                    "type": "string",
                    "description": "The GitHub repository to search, formatted as '<owner>/<repo>'.",
                },
                "query": {
                    "type": "string",
                    "description": "The query to search for in the repository.",
                },
            },
            "required": ["repo", "query"],
        }

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        repo = arguments.get("repo", "")
        query = arguments.get("query", "")

        if not repo:
            return {"error": "repo parameter is required"}
        if not query:
            return {"error": "query parameter is required"}
        if "/" not in repo:
            return {"error": "repo must be formatted as '<owner>/<repo>'"}

        try:
            search_url = f"https://api.github.com/search/code?q={urllib.parse.quote(query)}+repo:{urllib.parse.quote(repo)}"
            token = resolve_github_token(self.github_token)
            headers = github_headers(token)
            async with ClientSession() as session:
                async with session.get(search_url, headers=headers) as resp:
                    if resp.status != 200:
                        return github_error(resp, token)
                    data = await resp.json()

            items = data.get("items", [])[:10]
            results = []
            for item in items:
                results.append(
                    {
                        "path": item.get("path"),
                        "url": item.get("html_url"),
                        "repository": item.get("repository", {}).get("full_name"),
                    }
                )
            return {
                "repo": repo,
                "query": query,
                "results": results,
                "count": len(results),
            }
        except Exception as exc:
            return {"error": f"GitHub repo search failed: {exc}"}


class GithubTextSearchTool(MCPTool):
    """Lexically search a GitHub repository or organisation for files with specific keywords."""

    @property
    def description(self) -> str:
        return (
            "Lexically searches a GitHub repository or organization for files containing "
            "specific keywords or code patterns. Use 'owner/repo' to search a single repository "
            "or an org name (no slash) to search across an entire organization. "
            "Unlike semantic search, this uses keyword matching."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "scope": {
                    "type": "string",
                    "description": "GitHub scope: 'owner/repo' for a single repo, or an org name for org-wide search.",
                },
                "query": {
                    "type": "string",
                    "description": "Keyword search query. Supports GitHub code search syntax (e.g. 'language:python', 'path:src/').",
                },
                "maxResults": {
                    "type": "number",
                    "description": "Maximum number of search results to return (default: 100)",
                    "default": 100,
                },
            },
            "required": ["scope", "query"],
        }

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        scope = arguments.get("scope", "")
        query = arguments.get("query", "")
        max_results = int(arguments.get("maxResults", 100))

        if not scope:
            return {"error": "scope parameter is required"}
        if not query:
            return {"error": "query parameter is required"}

        try:
            # Determine if scope is a repo or an org
            if "/" in scope:
                qualifier = f"repo:{scope}"
            else:
                qualifier = f"org:{scope}"

            search_url = (
                f"https://api.github.com/search/code"
                f"?q={urllib.parse.quote(query)}+{urllib.parse.quote(qualifier)}"
                f"&per_page={min(max_results, 100)}"
            )
            token = resolve_github_token(self.github_token)
            headers = github_headers(token)
            async with ClientSession() as session:
                async with session.get(search_url, headers=headers) as resp:
                    if resp.status != 200:
                        return github_error(resp, token)
                    data = await resp.json()

            items = data.get("items", [])[:max_results]
            results = []
            for item in items:
                results.append(
                    {
                        "path": item.get("path"),
                        "url": item.get("html_url"),
                        "repository": item.get("repository", {}).get("full_name"),
                        "name": item.get("name"),
                    }
                )
            return {
                "scope": scope,
                "query": query,
                "results": results,
                "count": len(results),
            }
        except Exception as exc:
            return {"error": f"GitHub text search failed: {exc}"}


class ApplyPatchTool(MCPTool):
    """Apply a unified diff patch to a file or directory using the system 'patch' command."""

    @property
    def description(self) -> str:
        return (
            "Apply a unified diff patch to a target file or directory using the system 'patch' command. "
            "Provide the target path, patch content, and optional parameters for strip level, backup, and dry run. "
            "Returns success status, output from the patch command, and any error messages."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "target_path": {
                    "type": "string",
                    "description": "Path to the target file or directory to patch",
                },
                "patch_content": {
                    "type": "string",
                    "description": "The unified diff patch content to apply",
                },
                "strip": {
                    "type": "integer",
                    "description": "Number of leading path components to strip from file paths in the patch (default: 1)",
                    "default": 1,
                },
                "backup": {
                    "type": "boolean",
                    "description": "Whether to create backup files before patching (default: false)",
                    "default": False,
                },
                "dry_run": {
                    "type": "boolean",
                    "description": (
                        "If true, perform a dry run without making changes (default: false). "
                        "The output will indicate whether the patch would apply cleanly."
                    ),
                    "default": False,
                },
            },
            "required": ["target_path", "patch_content"],
        }

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        from .pa_provider import resolve_workspace_path
        from .apply_patch import apply_patch_with_fallback

        target_path = arguments.get("target_path", "")
        patch_content = arguments.get("patch_content", "")
        backup = bool(arguments.get("backup", False))
        dry_run = bool(arguments.get("dry_run", False))
        user_id = arguments.get("user_id")
        workspace_secret = arguments.get("workspace_secret")
        try:
            target, workspace = resolve_workspace_path(
                target_path, user_id=user_id, workspace_secret=workspace_secret, for_write=False
            )
            if not str(target).startswith(str(workspace)):
                return {"error": "Access outside the workspace is not allowed"}
            if not target.exists():
                return {"error": f"File not found: {target_path}"}
        except Exception as exc:
            return {"error": f"Invalid target path: {exc}"}

        # Not given: git style names ("a/file") first, then plain ones.
        strip = arguments.get("strip")
        try:
            strips = (1, 0) if strip is None else (max(0, int(strip)),)
        except (TypeError, ValueError):
            return {"error": "strip must be a number"}
        result: Dict[str, Any] = {}
        for level in strips:
            attempt = await asyncio.to_thread(
                apply_patch_with_fallback, patch_content, str(target), backup, dry_run, level
            )
            if attempt["success"]:
                return attempt
            result = result or attempt
        return result


class TokenOptimizerTool(MCPTool):
    """Optimize a prompt (messages list) to reduce token waste before sending to providers.

    Wraps the optional `token_optimizer` plugin
    (https://github.com/alexgreensh/token-optimizer). When the package is not
    installed the tool reports that it is unavailable so callers can fall back
    to the built-in request optimizer.
    """

    @property
    def description(self) -> str:
        return (
            "Optimize a prompt (OpenAI-style messages list) to cut wasted input tokens "
            "before it reaches AI providers. Compresses verbose system prompts, repeated "
            "tool output, and stale context. Requires the optional `token_optimizer` package. "
            "Returns the optimized messages and the number of tokens saved."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "messages": {
                    "type": "array",
                    "description": "OpenAI-style messages list to optimize.",
                    "items": {"type": "object"},
                },
                "tools": {
                    "type": "array",
                    "description": "Optional list of tool definitions to compress alongside the messages.",
                    "items": {"type": "object"},
                },
            },
            "required": ["messages"],
        }

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        from ..tools.token_optimizer import (
            is_available,
            get_install_path,
            optimize_messages,
        )

        if not is_available():
            return {
                "available": False,
                "error": (
                    "token_optimizer package is not installed. "
                    "Install it from https://github.com/alexgreensh/token-optimizer "
                    "to enable prompt optimization."
                ),
            }

        messages = arguments.get("messages")
        if not isinstance(messages, list) or not messages:
            return {"available": True, "error": "messages must be a non-empty list"}

        tools = arguments.get("tools")
        # Copy so we don't mutate the caller's input across the MCP boundary.
        messages_copy = [dict(m) if isinstance(m, dict) else m for m in messages]
        tools_copy = (
            [dict(t) if isinstance(t, dict) else t for t in tools]
            if isinstance(tools, list)
            else None
        )

        from ..typing import Messages

        try:
            saved_tokens, logs = optimize_messages(cast(Messages, messages_copy), tools_copy)
        except Exception as exc:
            return {"available": True, "error": f"Optimization failed: {exc}"}

        return {
            "available": True,
            "install_path": get_install_path(),
            "saved_tokens": saved_tokens,
            "logs": logs,
            "optimized_messages": messages_copy,
        }

class _SharedCDPSession:
    """Shared CDP session used by all MCP browser tools.

    Browser tools reuse a single browser tab so page state (URL, cookies,
    JavaScript globals) survives between tool calls. The session is closed
    automatically after ``idle_timeout`` seconds without use and re-opened
    on demand. The idle timeout can be configured with the
    ``G4F_MCP_BROWSER_IDLE_TIMEOUT`` environment variable in seconds
    (``0`` disables auto-close).
    """

    _DEFAULT_IDLE_TIMEOUT = 300.0

    def __init__(self, idle_timeout: Optional[float] = None) -> None:
        if idle_timeout is None:
            try:
                idle_timeout = float(
                    os.environ.get("G4F_MCP_BROWSER_IDLE_TIMEOUT", self._DEFAULT_IDLE_TIMEOUT)
                )
                if not math.isfinite(idle_timeout) or idle_timeout < 0:
                    raise ValueError
            except (TypeError, ValueError):
                # 0 disables auto-close; empty/invalid/negative/nan/inf
                # fall back to the default instead of disabling it silently.
                idle_timeout = self._DEFAULT_IDLE_TIMEOUT
        self.idle_timeout = idle_timeout
        self._session: Optional[CDPSession] = None
        self._lock: Optional[asyncio.Lock] = None
        self._idle_task: Optional[asyncio.Task[Any]] = None
        self._last_use: float = time.monotonic()

    async def get(self) -> CDPSession:
        """Return the shared session, (re)starting it when necessary."""
        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:
            self._cancel_idle_task()
            if self._session is None or not self._session.is_alive:
                if self._session is not None:
                    try:
                        await self._session.close()
                    except Exception:
                        pass
                from ..requests.cdp import CDPSession

                session = CDPSession()
                await session.start()
                self._session = session
            return self._session

    def touch(self) -> None:
        """Mark the session as used and (re)start the idle timer."""
        self._last_use = time.monotonic()
        if self.idle_timeout > 0 and self._session is not None and self._idle_task is None:
            self._idle_task = asyncio.create_task(self._close_after_idle())

    def _cancel_idle_task(self) -> None:
        if self._idle_task is not None:
            self._idle_task.cancel()
            self._idle_task = None

    async def _close_after_idle(self) -> None:
        try:
            while True:
                remaining = self.idle_timeout - (time.monotonic() - self._last_use)
                if remaining <= 0:
                    break
                await asyncio.sleep(remaining)
        except asyncio.CancelledError:
            return
        # Detach before closing so close() does not cancel this task itself.
        self._idle_task = None
        debug.log("MCP: Closing idle shared browser session")
        await self.close()

    async def close(self) -> None:
        """Close the shared session and cancel the idle timer."""
        self._cancel_idle_task()
        session, self._session = self._session, None
        if session is not None:
            try:
                await session.close()
            except Exception:
                pass


_shared_browser_session = _SharedCDPSession()

async def _get_shared_cdp_session() -> CDPSession:
    """Get the shared CDP session and reset its idle timer."""
    session = await _shared_browser_session.get()
    _shared_browser_session.touch()
    return session

async def _get_page_state(session: CDPSession) -> Dict[str, Any]:
    """Collect common page state (url, title, text excerpt) from a CDP session."""
    state: Dict[str, Any] = {}
    try:
        state["url"] = await session.evaluate_js("location.href")
    except Exception:
        state["url"] = None
    try:
        state["title"] = await session.evaluate_js("document.title")
    except Exception:
        state["title"] = None
    return state

class BrowserNavigateTool(MCPTool):
    """Navigate a CDP-driven browser to a URL and return the page state."""

    @property
    def description(self) -> str:
        return (
            "Navigate a browser (Chrome DevTools Protocol session) to a URL and wait for "
            "the page to load. Returns the page URL, title and a plain-text excerpt of the "
            "page content. The browser session is shared with browser_evaluate and "
            "browser_screenshot, so page state persists between tool calls. It closes "
            "automatically after an idle period. Use browser_evaluate for deeper interaction."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "The absolute URL to navigate to (http:// or https://)",
                },
                "waitForIdle": {
                    "type": "boolean",
                    "description": "Wait for network activity to settle after load (default: true)",
                    "default": True,
                },
                "maxChars": {
                    "type": "number",
                    "description": "Maximum number of text characters to return (default: 4000)",
                    "default": 4000,
                },
            },
            "required": ["url"],
        }

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        url = arguments.get("url", "")
        if not url:
            return {"error": "url parameter is required"}
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in ("http", "https"):
            return {"error": "Only http:// and https:// URLs are supported"}

        max_chars = int(arguments.get("maxChars", 4000))
        wait_for_idle = bool(arguments.get("waitForIdle", True))
        try:
            session = await _get_shared_cdp_session()
            await session.navigate(url)
            if wait_for_idle:
                try:
                    await session.wait_for_network_idle(idle_time=0.5, timeout=10.0)
                except Exception:
                    pass
            state = await _get_page_state(session)
            try:
                text = await session.evaluate_js("document.body ? document.body.innerText : ''")
            except Exception:
                text = ""
            text = (text or "").strip()
            return {
                "url": state.get("url") or url,
                "title": state.get("title"),
                "content": text[:max_chars],
                "truncated": len(text) > max_chars,
                "totalChars": len(text),
            }
        except Exception as exc:
            return {"error": f"Browser navigation failed: {exc}"}

class BrowserEvaluateTool(MCPTool):
    """Evaluate JavaScript in the current CDP browser page."""

    @property
    def description(self) -> str:
        return (
            "Evaluate JavaScript in the currently open browser page (Chrome DevTools Protocol). "
            "The expression may be async (await is supported). Returns the JSON value of the "
            "expression. The browser session is shared with browser_navigate and "
            "browser_screenshot, so page state persists between tool calls. Use "
            "browser_navigate first to open a page."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "JavaScript expression to evaluate, e.g. 'document.title' or 'document.body.innerText.slice(0, 1000)'",
                },
            },
            "required": ["expression"],
        }

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        expression = arguments.get("expression", "")
        if not expression:
            return {"error": "expression parameter is required"}

        try:
            session = await _get_shared_cdp_session()
            state = await _get_page_state(session)
            if not state.get("url") or state.get("url") in ("about:blank", ""):
                return {"error": "No page open. Use browser_navigate first."}
            value = await session.evaluate_js(expression)
            result: Dict[str, Any] = {"url": state.get("url"), "title": state.get("title")}
            if isinstance(value, str):
                max_chars = int(arguments.get("maxChars", 8000))
                result["result"] = value[:max_chars]
                result["truncated"] = len(value) > max_chars
            else:
                result["result"] = value
            return result
        except Exception as exc:
            return {"error": f"Browser evaluation failed: {exc}"}

class BrowserScreenshotTool(MCPTool):
    """Capture a screenshot of the current page via the shared CDP browser."""

    @property
    def description(self) -> str:
        return (
            "Capture a screenshot of the currently open browser page (Chrome DevTools "
            "Protocol). Optionally navigate to a URL first. The screenshot is saved to "
            "the g4f media directory and the file path is returned. The browser session "
            "is shared with browser_navigate / browser_evaluate and stays open afterwards."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "Optional absolute URL to navigate to before capturing (http:// or https://). If omitted, the currently open page is captured.",
                },
                "fullPage": {
                    "type": "boolean",
                    "description": "Capture the full scrollable page instead of only the viewport (default: false)",
                    "default": False,
                },
            },
        }

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        url = (arguments.get("url") or "").strip()
        if url:
            parsed = urllib.parse.urlparse(url)
            if parsed.scheme not in ("http", "https"):
                return {"error": "Only http:// and https:// URLs are supported"}

        full_page = bool(arguments.get("fullPage", False))
        try:
            session = await _get_shared_cdp_session()
            if url:
                await session.navigate(url)
                try:
                    await session.wait_for_network_idle(idle_time=0.5, timeout=10.0)
                except Exception:
                    pass
            state = await _get_page_state(session)
            if not state.get("url") or state.get("url") in ("about:blank", ""):
                return {"error": "No page open. Use browser_navigate first or pass a url."}
            params: Dict[str, Any] = {"format": "png"}
            if full_page:
                params["captureBeyondViewport"] = True
            capture = await session.call("Page.captureScreenshot", **params)
            image_bytes = base64.b64decode(capture["data"])
            filepath = _save_screenshot(image_bytes, state.get("url") or url)
            basename = os.path.basename(filepath)
            origin = arguments.get("origin")
            screenshot_url = f"{origin}/screenshot/{basename}" if origin else None
            return {
                "url": state.get("url") or url,
                "title": state.get("title"),
                "screenshot": filepath,
                "fullPage": full_page,
                **({
                    "screenshot_url": screenshot_url} if screenshot_url else {}
                )
            }
        except Exception as exc:
            return {"error": f"Screenshot failed: {exc}"}

def _save_screenshot(image_bytes: bytes, url: str) -> str:
    """Save raw screenshot bytes to the g4f screenshot directory."""
    from ..files import secure_filename
    from ..requests.cdp import get_screenshot_dir

    slug = secure_filename(urllib.parse.urlparse(url).netloc or "page") or "page"
    filename = f"mcp_{time.strftime('%Y%m%d-%H%M%S')}_{slug}.png"
    filepath = os.path.join(get_screenshot_dir(), filename)
    base, ext = os.path.splitext(filepath)
    counter = 1
    while os.path.exists(filepath):
        filepath = f"{base}_{counter}{ext}"
        counter += 1
    with open(filepath, "wb") as file:
        file.write(image_bytes)
    return filepath

async def _browser_eval(arguments: Dict[str, Any], expression: str) -> Any:
    """Run JS in the relay target ``targetId`` if given, else in the shared CDP tab."""
    target_id = arguments.get("targetId")
    if target_id:
        from ..api.cdp_relay import relay
        return await relay.evaluate(target_id, expression)
    session = await _get_shared_cdp_session()
    return await session.evaluate_js(expression)

async def _browser_snapshot(arguments: Dict[str, Any]) -> Optional[str]:
    """Snapshot the relay target or shared tab, including cross-origin frames."""
    from .browser_dom import SNAPSHOT_JS, snapshot_frames

    target_id = arguments.get("targetId")
    if target_id:
        from ..api.cdp_relay import relay
        html = await snapshot_frames(
            lambda method, **params: relay.call(target_id, method, **params)
        )
        return html or await relay.evaluate(target_id, SNAPSHOT_JS)
    session = await _get_shared_cdp_session()
    html = await snapshot_frames(session.call)
    return html or await session.evaluate_js(SNAPSHOT_JS)

_TARGET_PROP = {
    "type": "string",
    "description": "Optional /browser target id (e.g. 'extension:123'); defaults to the shared browser tab",
}

class BrowserSnapshotTool(MCPTool):
    """Return a script-free HTML copy of the page with data-index on interactive elements."""

    @property
    def description(self) -> str:
        return (
            "Get a standalone HTML copy (scripts removed, CSS inlined) of the current browser "
            "page. Buttons, links, inputs, selects, textareas and contenteditable elements carry "
            "a data-index attribute usable with the browser action route."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {"type": "object", "properties": {"targetId": _TARGET_PROP}}

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        try:
            return {"html": await _browser_snapshot(arguments)}
        except Exception as exc:
            return {"error": f"Browser snapshot failed: {exc}"}

class BrowserClickSelectorTool(MCPTool):
    """Click the element matching a CSS selector."""

    @property
    def description(self) -> str:
        return (
            "Click the first element matching a CSS selector. Addressing by selector "
            "does not depend on data-index values from browser_snapshot, so it stays "
            "stable when the number of elements on the page changes."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "selector": {"type": "string", "description": "CSS selector of the element to click"},
                "targetId": _TARGET_PROP,
            },
            "required": ["selector"],
        }

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        from .browser_dom import selector_click_js
        selector = str(arguments.get("selector", "")).strip()
        if not selector:
            return {"error": "selector parameter is required"}
        try:
            return cast(Dict[str, Any], await _browser_eval(arguments, selector_click_js(selector)))
        except Exception as exc:
            return {"error": f"Browser click by selector failed: {exc}"}

class BrowserTypeSelectorTool(MCPTool):
    """Type text into the element matching a CSS selector."""

    @property
    def description(self) -> str:
        return (
            "Set the text of the input, textarea or contenteditable element matching a CSS "
            "selector."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "selector": {"type": "string", "description": "CSS selector of the input element"},
                "text": {"type": "string", "description": "Text to enter"},
                "clear": {"type": "boolean", "description": "Replace existing text (default: true)", "default": True},
                "submit": {"type": "boolean", "description": "Press Enter / submit the form afterwards (default: false)", "default": False},
                "targetId": _TARGET_PROP,
            },
            "required": ["selector", "text"],
        }

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        from .browser_dom import selector_type_js
        selector = str(arguments.get("selector", "")).strip()
        if not selector:
            return {"error": "selector parameter is required"}
        try:
            js = selector_type_js(
                selector,
                str(arguments.get("text", "")),
                bool(arguments.get("clear", True)),
                bool(arguments.get("submit", False)),
            )
            return cast(Dict[str, Any], await _browser_eval(arguments, js))
        except Exception as exc:
            return {"error": f"Browser type by selector failed: {exc}"}

class BrowserSelectSelectorTool(MCPTool):
    """Choose a <select> option in the element matching a CSS selector."""

    @property
    def description(self) -> str:
        return "Select an option (by value or visible text) in the <select> matching a CSS selector."

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "selector": {"type": "string", "description": "CSS selector of the <select> element"},
                "value": {"type": "string", "description": "Option value or visible text"},
                "targetId": _TARGET_PROP,
            },
            "required": ["selector", "value"],
        }

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        from .browser_dom import selector_select_js
        selector = str(arguments.get("selector", "")).strip()
        if not selector:
            return {"error": "selector parameter is required"}
        try:
            return cast(Dict[str, Any], await _browser_eval(
                arguments, selector_select_js(selector, str(arguments.get("value", "")))
            ))
        except Exception as exc:
            return {"error": f"Browser select by selector failed: {exc}"}

class BrowserScrapeTool(MCPTool):
    """Read text, an attribute or Markdown from the element matching a selector."""

    @property
    def description(self) -> str:
        return (
            "Read content from the first element matching a CSS selector. Without an "
            "attribute the element is converted to Markdown (headings, links, images, "
            "lists, code, tables); pass attribute to read a single attribute such as "
            "'href' or 'src'."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "selector": {"type": "string", "description": "CSS selector of the element to read"},
                "attribute": {"type": "string", "description": "Optional attribute to read instead of the element content"},
                "maxChars": {"type": "number", "description": "Maximum number of characters to return (default: 8000)", "default": 8000},
                "targetId": _TARGET_PROP,
            },
            "required": ["selector"],
        }

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        from .browser_dom import selector_scrape_js
        selector = str(arguments.get("selector", "")).strip()
        if not selector:
            return {"error": "selector parameter is required"}
        try:
            result = await _browser_eval(
                arguments,
                selector_scrape_js(selector, str(arguments.get("attribute") or "")),
            )
        except Exception as exc:
            return {"error": f"Browser scrape failed: {exc}"}
        if not isinstance(result, dict):
            result = {"ok": True, "value": result}
        max_chars = int(arguments.get("maxChars", 8000))
        value = result.get("value")
        if isinstance(value, str) and len(value) > max_chars:
            result["value"] = value[:max_chars]
            result["truncated"] = True
            result["totalChars"] = len(value)
        result["selector"] = selector
        return result

class BrowserExistsTool(MCPTool):
    """Check whether an element matching a selector exists."""

    @property
    def description(self) -> str:
        return (
            "Check whether at least one element matches the given CSS selector. Useful "
            "for verifying page state or polling after an action."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "selector": {"type": "string", "description": "CSS selector to test"},
                "targetId": _TARGET_PROP,
            },
            "required": ["selector"],
        }

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        from .browser_dom import selector_exists_js
        selector = str(arguments.get("selector", "")).strip()
        if not selector:
            return {"error": "selector parameter is required"}
        try:
            result = await _browser_eval(arguments, selector_exists_js(selector))
        except Exception as exc:
            return {"error": f"Browser exists check failed: {exc}"}
        exists = bool(result.get("ok")) if isinstance(result, dict) else bool(result)
        return {"selector": selector, "exists": exists}

class BrowserCloseTool(MCPTool):
    """Close the shared CDP browser session."""

    @property
    def description(self) -> str:
        return (
            "Close the shared browser session (Chrome DevTools Protocol) used by the "
            "browser tools. It is also closed automatically after an idle period; use "
            "this tool to release it immediately."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {"type": "object", "properties": {}}

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        await _shared_browser_session.close()
        return {"closed": True}

class NotebookCreateTool(MCPTool):
    """Create a markdown notebook file in the workspace ``notebooks/`` directory."""

    @property
    def description(self) -> str:
        return (
            "Create a markdown notebook (.md file) in the workspace/notebooks directory. "
            "Notebooks are plain markdown files that can be listed with notebook_list and read "
            "with file_read. The name is normalized (spaces become dashes, .md appended)."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Notebook name, e.g. 'research-notes' or 'My Ideas'. '.md' is appended if missing.",
                },
                "content": {
                    "type": "string",
                    "description": "Markdown content of the notebook",
                },
                "overwrite": {
                    "type": "boolean",
                    "description": "If true, overwrite an existing notebook (default: false)",
                    "default": False,
                },
            },
            "required": ["name", "content"],
        }

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        from .pa_provider import resolve_workspace_path

        name = (arguments.get("name") or "").strip()
        content = arguments.get("content")
        overwrite = bool(arguments.get("overwrite", False))

        if not name:
            return {"error": "name parameter is required"}
        if content is None:
            return {"error": "content parameter is required"}

        # Normalize the notebook name: keep it a safe single path segment.
        safe_name = re.sub(r"[^\w\- ]", "", name).strip().replace(" ", "-")
        if not safe_name:
            return {"error": f"Invalid notebook name: {name}"}
        if not safe_name.lower().endswith(".md"):
            safe_name += ".md"

        rel_path = f"notebooks/{safe_name}"
        user_id = arguments.get("user_id")
        workspace_secret = arguments.get("workspace_secret")
        try:
            target, workspace = resolve_workspace_path(
                rel_path, user_id=user_id, workspace_secret=workspace_secret, for_write=True
            )
            if not str(target).startswith(str(workspace)):
                return {"error": "Access outside the workspace is not allowed"}
            existed = target.exists()
            if existed and not overwrite:
                return {
                    "error": f"Notebook already exists: {rel_path}. Use overwrite=true to replace it."
                }
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            result: Dict[str, Any] = {
                "notebook": rel_path,
                "name": safe_name,
                "created": not existed,
                "overwritten": existed,
                "size": len(content),
            }
            origin = arguments.get("origin")
            if origin:
                result["url"] = f"{origin}/pa/files/{rel_path}"
            return result
        except Exception as exc:
            return {"error": f"Notebook creation failed: {exc}"}

class NotebookListTool(MCPTool):
    """List markdown notebook files in the workspace ``notebooks/`` directory."""

    @property
    def description(self) -> str:
        return (
            "List markdown notebooks (.md files) in the workspace/notebooks directory. "
            "Returns notebook names, paths, sizes and modification times sorted by newest first."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Optional filter: only notebooks whose name contains this text (case-insensitive)",
                },
            },
            "required": [],
        }

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        from .pa_provider import resolve_workspace_path

        query = (arguments.get("query") or "").strip().lower()
        user_id = arguments.get("user_id")
        workspace_secret = arguments.get("workspace_secret")
        try:
            notebooks_dir, workspace = resolve_workspace_path(
                "notebooks", user_id=user_id, workspace_secret=workspace_secret, for_write=False
            )
            if not str(notebooks_dir).startswith(str(workspace)):
                return {"error": "Access outside the workspace is not allowed"}
            if not notebooks_dir.exists() or not notebooks_dir.is_dir():
                return {"notebooks": [], "count": 0}

            notebooks = []
            for entry in sorted(notebooks_dir.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True):
                if query and query not in entry.name.lower():
                    continue
                stat = entry.stat()
                notebooks.append({
                    "name": entry.name,
                    "path": f"notebooks/{entry.name}",
                    "size": stat.st_size,
                    "modified": int(stat.st_mtime),
                })

            return {"notebooks": notebooks, "count": len(notebooks)}
        except Exception as exc:
            return {"error": f"Notebook listing failed: {exc}"}


class BrowsingSearchTool(MCPTool):
    """Search free and paid browsing APIs through the g4f browsing catalog."""

    @property
    def description(self) -> str:
        return (
            "Search the web across keyless and configured paid APIs (Wikipedia, Hacker News, "
            "DuckDuckGo, Brave, Tavily, SearXNG, arXiv, GitHub, ...). Returns titles, URLs, "
            "snippets and per-API errors. No API key is required unless a paid API is selected."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The search query."},
                "apis": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional API ids from the browsing catalog (e.g. wikipedia, brave).",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of results (default: 8).",
                    "default": 8,
                },
            },
            "required": ["query"],
        }

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        from ..browsing import search

        query = (arguments.get("query") or "").strip()
        if not query:
            return {"error": "query parameter is required"}
        try:
            return await search(
                query,
                apis=arguments.get("apis") or [],
                limit=int(arguments.get("limit") or 8),
            )
        except Exception as exc:
            return {"error": f"Browsing search failed: {exc}"}


class LiveFeedTool(MCPTool):
    """Read an RSS/Atom feed as a live conversation."""

    @property
    def description(self) -> str:
        return (
            "Read any public RSS or Atom feed. Returns the feed metadata and entries; set "
            "as_conversation=true to receive the same chat message format used by the live "
            "feed conversation list in the UI."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Absolute RSS/Atom feed URL."},
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of entries (default: 20).",
                    "default": 20,
                },
                "as_conversation": {
                    "type": "boolean",
                    "description": "Return a conversation object instead of the raw feed.",
                    "default": False,
                },
            },
            "required": ["url"],
        }

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        from ..browsing import feed_to_conversation, fetch_feed

        url = (arguments.get("url") or "").strip()
        if not url:
            return {"error": "url parameter is required"}
        try:
            feed = await fetch_feed(url, limit=int(arguments.get("limit") or 20))
            if arguments.get("as_conversation"):
                return feed_to_conversation(feed)
            return feed
        except Exception as exc:
            return {"error": f"Feed request failed: {exc}"}


class BrowsingTriggerTool(MCPTool):
    """Create, list, run and delete prompt-created browsing triggers."""

    @property
    def description(self) -> str:
        return (
            "Manage browsing triggers. Use action=create with a natural-language prompt "
            "(optionally a source url/query) to parse a trigger; action=list, action=run "
            "(id required) or action=delete (id required). Run returns new matching items "
            "and notifications with an action_prompt ready to send to a model."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["create", "list", "run", "delete"],
                    "description": "Operation to perform (default: list).",
                    "default": "list",
                },
                "prompt": {
                    "type": "string",
                    "description": "Natural-language trigger description for action=create.",
                },
                "source": {
                    "type": "object",
                    "description": "Optional source: {type: rss|web|search, url, query, api}.",
                },
                "id": {"type": "string", "description": "Trigger id for run/delete."},
                "save": {
                    "type": "boolean",
                    "description": "When false, only parse a create prompt and return the draft.",
                    "default": True,
                },
            },
        }

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        from ..browsing import (
            create_trigger,
            delete_trigger,
            list_triggers,
            parse_trigger_prompt,
            run_trigger,
        )

        action = (arguments.get("action") or "list").lower()
        try:
            if action == "list":
                triggers = list_triggers()
                return {"triggers": triggers, "count": len(triggers)}
            if action == "create":
                prompt = (arguments.get("prompt") or "").strip()
                if not prompt:
                    return {"error": "prompt parameter is required"}
                draft = parse_trigger_prompt(prompt, arguments.get("source"))
                if arguments.get("save", True):
                    return create_trigger(draft)
                return {"trigger": draft, "saved": False}
            if action == "run":
                trigger_id = arguments.get("id")
                if not trigger_id:
                    return {"error": "id parameter is required"}
                return await run_trigger(trigger_id)
            if action == "delete":
                trigger_id = arguments.get("id")
                if not trigger_id:
                    return {"error": "id parameter is required"}
                return {"deleted": delete_trigger(trigger_id), "id": trigger_id}
            return {"error": f"Unknown action '{action}'"}
        except Exception as exc:
            return {"error": f"Trigger operation failed: {exc}"}


class BrowsingCatalogTool(MCPTool):
    """List the free and paid browsing APIs known to g4f."""

    @property
    def description(self) -> str:
        return (
            "List browsing APIs, their pricing tier, capabilities and whether their credential "
            "is configured. Use the returned ids with BrowsingSearchTool."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "category": {"type": "string", "description": "Optional category filter."},
                "capability": {"type": "string", "description": "search, feed or fetch."},
                "available_only": {
                    "type": "boolean",
                    "description": "Only return APIs usable in the current environment.",
                    "default": False,
                },
            },
        }

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        from ..browsing import list_apis

        apis = list_apis(
            category=arguments.get("category"),
            capability=arguments.get("capability"),
            include_unavailable=not arguments.get("available_only", False),
        )
        return {"apis": apis, "count": len(apis), "available": sum(1 for api in apis if api["available"])}


class FastBrowseTool(MCPTool):
    """Fetch several URLs concurrently with fast browsing."""

    @property
    def description(self) -> str:
        return (
            "Fetch up to several URLs in parallel, extract readable text and return status, "
            "content type, title and per-URL errors. Useful for quick research without a browser."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "urls": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "URLs to fetch in parallel.",
                },
                "max_words": {
                    "type": "integer",
                    "description": "Maximum words extracted per page (default: 800).",
                    "default": 800,
                },
                "concurrency": {
                    "type": "integer",
                    "description": "Maximum parallel requests (default: 6).",
                    "default": 6,
                },
            },
            "required": ["urls"],
        }

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        from ..browsing import fast_browse

        urls = arguments.get("urls") or []
        if isinstance(urls, str):
            urls = [urls]
        if not urls:
            return {"error": "urls parameter is required"}
        try:
            results = await fast_browse(
                urls,
                max_words=int(arguments.get("max_words") or 800),
                concurrency=int(arguments.get("concurrency") or 6),
            )
            return {"results": results, "count": len(results)}
        except Exception as exc:
            return {"error": f"Fast browse failed: {exc}"}


class BrowsingExecuteTool(MCPTool):
    """Execute an allow-listed operation from the browsing API catalog."""

    @property
    def description(self) -> str:
        return (
            "Execute a browsing catalog API operation. Examples: api=rss operation=feed url=...; "
            "api=wikipedia operation=search query=...; api=jina-reader operation=fetch url=..."
        )

    @property
    def input_schema(self) -> Dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "api": {
                    "type": "string",
                    "description": "Catalog id, e.g. rss, wikipedia, arxiv, brave.",
                },
                "operation": {
                    "type": "string",
                    "description": "search, feed or fetch. Defaults to search unless a url is given.",
                },
                "params": {
                    "type": "object",
                    "description": "Operation parameters: query, url, limit, max_words.",
                },
            },
            "required": ["api"],
        }

    async def execute(self, arguments: Dict[str, Any]) -> Dict[str, Any]:
        from ..browsing import execute_api

        api_id = arguments.get("api")
        if not api_id:
            return {"error": "api parameter is required"}
        params = dict(arguments.get("params") or {})
        if arguments.get("operation"):
            params["operation"] = arguments["operation"]
        try:
            return {"api": api_id, "result": await execute_api(api_id, params=params)}
        except Exception as exc:
            return {"error": f"Browsing execute failed: {exc}"}
