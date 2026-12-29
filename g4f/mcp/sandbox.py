"""Sandbox / container detection for the g4f MCP server.

The MCP server exposes powerful tools: sandboxed Python execution, workspace
file management and a shell / terminal command execution tool.

Container detection must never relax security on its own: the default Docker
deployment publishes the API port and bind-mounts the checkout, so treating
``/.dockerenv`` as proof of isolation turned ``POST /mcp`` into
unauthenticated remote code execution (issue #3652).  Therefore:

- Safe mode is **on by default everywhere**, container or not.  Only an
  explicit ``G4F_MCP_SAFE_MODE=0`` (or ``--mcp-safe-mode off``) disables it.
- The ``shell_execute`` tool is **off by default everywhere**.  Only an
  explicit ``G4F_MCP_SHELL=1`` opt-in registers it, and an explicit safe
  mode (``G4F_MCP_SAFE_MODE=1``, ``--safe``, demo mode) always wins.
- Sandbox detection is still reported (``sandboxed`` in the server info)
  for diagnostics.

All detection is passive (marker files, ``/proc`` cgroup data and well-known
environment variables) — no subprocesses are spawned.

Environment overrides:

- ``G4F_SANDBOX=1|0``       — force the sandbox detection result
- ``G4F_MCP_SAFE_MODE=1|0`` — force safe mode on / off (default: on)
- ``G4F_MCP_SHELL=1|0``     — opt in to the ``shell_execute`` tool
  (default: off; also set ``G4F_API_KEY`` before exposing it on a network)
- ``G4F_SANDBOX_BACKEND=boxlite`` — run shell commands in a BoxLite
  micro-VM (optional ``boxlite`` package, KVM/Hypervisor.framework);
  anything else, or any BoxLite failure, falls back to the local
  hardened subprocess executor. ``BOXLITE_TELEMETRY`` defaults to
  ``off`` before the package is imported.
"""

from __future__ import annotations

import os
from typing import Callable, List, Optional, Tuple

_TRUE_VALUES = ("1", "true", "yes", "on")
_FALSE_VALUES = ("0", "false", "no", "off")

#: Marker files that indicate a container / OS-level sandbox.
SANDBOX_MARKER_FILES: Tuple[str, ...] = (
    "/.dockerenv",  # Docker
    "/run/.containerenv",  # Podman
    "/.flatpak-info",  # Flatpak
)

#: Substrings looked for in /proc cgroup data.
CGROUP_HINTS: Tuple[str, ...] = (
    "docker",
    "containerd",
    "kubepods",
    "kubecri",
    "lxc",
    "podman",
    "garden",  # Cloud Foundry containers
    "scaleway-container",
    "libpod",
    "buildkit",
)

#: Environment variables whose presence indicates a sandbox / container.
SANDBOX_ENV_VARS: Tuple[str, ...] = (
    "container",  # OCI convention: container=docker|podman|oci
    "KUBERNETES_SERVICE_HOST",  # Kubernetes pod
    "SNAP",  # Snap package sandbox
    "SNAP_NAME",
    "FLATPAK_ID",  # Flatpak sandbox
)

#: Cached detection result (``None`` until the first call).
_sandboxed: Optional[bool] = None
_sandbox_reasons: List[str] = []


def _env_flag(name: str) -> Optional[bool]:
    """Return the boolean value of an environment override, or ``None``."""
    value = os.environ.get(name)
    if value is None:
        return None
    value = value.strip().lower()
    if value in _TRUE_VALUES:
        return True
    if value in _FALSE_VALUES:
        return False
    return None


def _read_text(path: str, limit: int = 65536) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as file:
            return file.read(limit)
    except OSError:
        return ""


def get_sandbox_reasons(refresh: bool = False) -> List[str]:
    """Return human-readable reasons why the environment counts as sandboxed.

    Returns an empty list when no sandbox was detected.  The result is cached;
    pass ``refresh=True`` to re-scan.
    """
    global _sandboxed, _sandbox_reasons

    override = _env_flag("G4F_SANDBOX")
    if override is not None:
        return ["G4F_SANDBOX override"] if override else []

    if _sandboxed is not None and not refresh:
        return list(_sandbox_reasons)

    reasons: List[str] = []

    for marker in SANDBOX_MARKER_FILES:
        if os.path.exists(marker):
            reasons.append(f"marker file {marker}")

    for var in SANDBOX_ENV_VARS:
        if os.environ.get(var):
            reasons.append(f"environment variable {var}")

    for cgroup_path in ("/proc/self/cgroup", "/proc/1/cgroup"):
        content = _read_text(cgroup_path).lower()
        if not content:
            continue
        for hint in CGROUP_HINTS:
            if hint in content:
                reasons.append(f"cgroup hint '{hint}' in {cgroup_path}")
                break

    # De-duplicate while preserving order (self and pid 1 cgroups often match).
    seen = set()
    deduped: List[str] = []
    for reason in reasons:
        if reason not in seen:
            seen.add(reason)
            deduped.append(reason)

    _sandboxed = bool(deduped)
    _sandbox_reasons = deduped
    return list(deduped)


def detect_sandbox(refresh: bool = False) -> bool:
    """Return ``True`` when the process runs inside a sandbox / container.

    Detection is passive and cached.  ``G4F_SANDBOX`` overrides the result.
    """
    override = _env_flag("G4F_SANDBOX")
    if override is not None:
        return override
    if _sandboxed is None or refresh:
        get_sandbox_reasons(refresh=refresh)
    return bool(_sandboxed)


def safe_mode_override() -> Optional[bool]:
    """Return the explicit ``G4F_MCP_SAFE_MODE`` setting, or ``None``."""
    return _env_flag("G4F_MCP_SAFE_MODE")


def safe_mode_enabled() -> bool:
    """Return ``True`` when the MCP server should run in safe mode.

    Safe mode is on by default in every environment — a detected
    container/sandbox is not proof of isolation (the default Docker
    deployment publishes the port and bind-mounts the checkout).
    ``G4F_MCP_SAFE_MODE=0`` is the explicit opt-out.
    """
    override = safe_mode_override()
    if override is not None:
        return override
    return True


def shell_override() -> Optional[bool]:
    """Return the explicit ``G4F_MCP_SHELL`` setting, or ``None``."""
    return _env_flag("G4F_MCP_SHELL")


def shell_tool_enabled() -> bool:
    """Return ``True`` when the shell / terminal execution tool may be active.

    The ``shell_execute`` tool requires an explicit ``G4F_MCP_SHELL=1``
    opt-in; container detection alone never enables it.  An explicit
    ``G4F_MCP_SAFE_MODE=1`` always wins over the opt-in.
    """
    if safe_mode_override() is True:
        return False
    return shell_override() is True


# ---------------------------------------------------------------------------
# Hardened subprocess executor (resource limits / output cap / no network)
# ---------------------------------------------------------------------------

import asyncio
import re
import shutil
import signal
import subprocess
from dataclasses import dataclass, field
from typing import Any, Dict

#: Modules that give sandboxed Python network access.
NETWORK_MODULES = frozenset(
    {"aiohttp", "requests", "urllib", "urllib3", "http", "socket", "ssl", "g4f"}
)

_SECRET_ENV_RE = re.compile(
    r"(KEY|TOKEN|SECRET|PASSWORD|PASSWD|AUTH|CREDENTIAL|COOKIE|SESSION|PRIVATE)",
    re.IGNORECASE,
)
_ENV_ALLOWLIST = (
    "PATH", "HOME", "LANG", "TERM", "USER", "LOGNAME", "SHELL", "TMPDIR",
    "TZ", "SYSTEMROOT", "WINDIR", "PATHEXT", "COMSPEC",
)


def _env_number(name: str, default: float, low: float, high: float) -> float:
    try:
        return min(max(float(os.environ[name]), low), high)
    except (KeyError, TypeError, ValueError):
        return default


@dataclass
class SandboxLimits:
    """Resource limits for one sandboxed subprocess execution.

    Callers may only tighten these; environment overrides
    (``G4F_SANDBOX_MEMORY_MB``, ``G4F_SANDBOX_CPU_SECONDS``,
    ``G4F_SANDBOX_MAX_OUTPUT_BYTES``, ``G4F_SANDBOX_ALLOW_NETWORK=0``)
    set the operator ceiling.
    """

    timeout: float = 30.0
    memory_mb: int = 512
    cpu_seconds: int = 35
    max_output_bytes: int = 40_000
    max_file_mb: int = 64
    allow_network: bool = True

    @classmethod
    def from_env(cls, timeout: float = 30.0, allow_network: Optional[bool] = None,
                 memory_mb: Optional[int] = None,
                 max_output_bytes: Optional[int] = None) -> "SandboxLimits":
        env_network = _env_flag("G4F_SANDBOX_ALLOW_NETWORK")
        network = True if env_network is None else env_network
        if allow_network is not None:
            network = network and bool(allow_network)
        mem_cap = int(_env_number("G4F_SANDBOX_MEMORY_MB", 512, 32, 8192))
        out_cap = int(_env_number("G4F_SANDBOX_MAX_OUTPUT_BYTES", 40_000, 256, 1_000_000))
        return cls(
            timeout=min(max(float(timeout), 0.1), 60.0),
            memory_mb=min(mem_cap, memory_mb) if memory_mb else mem_cap,
            cpu_seconds=int(_env_number("G4F_SANDBOX_CPU_SECONDS", 35, 1, 300)),
            max_output_bytes=min(out_cap, max_output_bytes) if max_output_bytes else out_cap,
            allow_network=network,
        )


def scrubbed_env(allow_network: bool = True) -> Dict[str, str]:
    """Minimal environment for sandboxed processes: no secrets inherited."""
    env = {k: os.environ[k] for k in _ENV_ALLOWLIST if k in os.environ}
    env.update({k: v for k, v in os.environ.copy().items() if k.startswith("LC_")})
    env = {k: v for k, v in env.items() if not _SECRET_ENV_RE.search(k)}
    env.setdefault("PATH", os.defpath)
    if not allow_network:
        # Best-effort when netns isolation is unavailable: blackhole proxies.
        for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY",
                    "ALL_PROXY", "all_proxy"):
            env[key] = "http://127.0.0.1:9"
        env["no_proxy"] = env["NO_PROXY"] = ""
    return env


def _preexec_limits(limits: SandboxLimits) -> Optional[Callable[[], None]]:
    """Return a preexec_fn applying POSIX rlimits, or None off POSIX."""
    if os.name != "posix":
        return None
    try:
        import resource
    except ImportError:
        return None

    def apply() -> None:  # runs in the child before exec
        def set_limit(kind: int, value: int) -> None:
            try:
                _, hard = resource.getrlimit(kind)
                if hard != resource.RLIM_INFINITY:
                    value = min(value, hard)
                resource.setrlimit(kind, (value, value))
            except (ValueError, OSError):
                pass

        set_limit(resource.RLIMIT_AS, limits.memory_mb * 1024 * 1024)
        set_limit(resource.RLIMIT_CPU, limits.cpu_seconds)
        set_limit(resource.RLIMIT_FSIZE, limits.max_file_mb * 1024 * 1024)
        set_limit(resource.RLIMIT_NOFILE, 256)
        set_limit(resource.RLIMIT_CORE, 0)

    return apply


_unshare_ok: Optional[bool] = None


def _network_namespace_available() -> bool:
    """Probe (once) whether unprivileged ``unshare -rn`` works here."""
    global _unshare_ok
    if _unshare_ok is None:
        _unshare_ok = False
        unshare = shutil.which("unshare")
        if unshare and os.name == "posix" and _env_flag("G4F_SANDBOX_UNSHARE") is not False:
            try:
                _unshare_ok = subprocess.run(
                    [unshare, "-rn", "true"], timeout=3,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                ).returncode == 0
            except (OSError, subprocess.SubprocessError):
                _unshare_ok = False
    return _unshare_ok


async def _read_capped(stream: Optional[asyncio.StreamReader], cap: int,
                       state: Dict[str, Any]) -> bytes:
    """Read a stream keeping at most *cap* bytes; count (and flag) the rest.

    Never buffers unbounded output in memory (the old communicate() path
    did, truncating only afterwards).
    """
    kept = state["kept"] = bytearray()  # Also for a command that is stopped.
    total = state["total"] = 0
    while stream is not None:
        chunk = await stream.read(8192)
        if not chunk:
            break
        total += len(chunk)
        state["total"] = total
        if len(kept) < cap:
            kept.extend(chunk[: cap - len(kept)])
        if total > max(cap * 10, 1_000_000):
            state["output_flood"] = True
            break
    state["total"] = total
    return bytes(kept)


async def _run_local_shell(command: str, cwd: str,
                              limits: Optional[SandboxLimits] = None) -> Dict[str, Any]:
    """Run *command* with timeout/memory/CPU/output limits and a scrubbed env.

    With ``allow_network=False`` the command runs in a fresh network
    namespace when ``unshare -rn`` is available (``network_isolated`` in the
    result says whether that actually happened; otherwise proxy blackholing
    is applied and isolation is honestly reported as False).
    """
    limits = limits or SandboxLimits.from_env()
    isolated = False
    argv: Optional[List[str]] = None
    if not limits.allow_network and await asyncio.to_thread(_network_namespace_available):
        argv = [shutil.which("unshare") or "unshare", "-rn", "/bin/sh", "-c", command]
        isolated = True
    kwargs: Dict[str, Any] = dict(
        cwd=cwd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        stdin=asyncio.subprocess.DEVNULL,
        env=scrubbed_env(limits.allow_network),
        start_new_session=os.name == "posix",
        preexec_fn=_preexec_limits(limits),
    )
    try:
        if argv is not None:
            process = await asyncio.create_subprocess_exec(*argv, **kwargs)
        else:
            process = await asyncio.create_subprocess_shell(command, **kwargs)
    except (OSError, ValueError) as exc:
        return {"error": f"Failed to start command: {exc}"}

    out_state: Dict[str, Any] = {}
    err_state: Dict[str, Any] = {}

    async def collect() -> Any:
        out, err = await asyncio.gather(
            _read_capped(process.stdout, limits.max_output_bytes, out_state),
            _read_capped(process.stderr, limits.max_output_bytes, err_state),
        )
        await process.wait()
        return out, err

    def kill() -> None:
        try:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
        except (OSError, ProcessLookupError):
            pass

    timed_out = False
    try:
        stdout, stderr = await asyncio.wait_for(collect(), timeout=limits.timeout)
    except asyncio.TimeoutError:
        timed_out = True
        stdout = bytes(out_state.get("kept", b""))
        stderr = bytes(err_state.get("kept", b""))
    except asyncio.CancelledError:
        # The request was cancelled: nothing waits for the command any more.
        kill()
        raise
    if timed_out or out_state.get("output_flood") or err_state.get("output_flood"):
        kill()
        try:
            await asyncio.wait_for(process.wait(), timeout=5)
        except (asyncio.TimeoutError, OSError):
            pass
    def decode(data: bytes, state: Dict[str, Any]) -> str:
        text = data.decode("utf-8", errors="replace")
        omitted = state.get("total", len(data)) - len(data)
        if omitted > 0:
            text += f"\n… [{omitted} bytes truncated]"
        return text

    if timed_out:
        return {"error": f"Command timed out after {limits.timeout:g}s and was killed",
                "command": command, "timed_out": True,
                "stdout": decode(stdout, out_state),
                "stderr": decode(stderr, err_state),
                "network_isolated": isolated}

    return {
        "command": command,
        "cwd": cwd,
        "exit_code": process.returncode,
        "stdout": decode(stdout, out_state),
        "stderr": decode(stderr, err_state),
        "network_isolated": isolated,
        "limits": {
            "timeout": limits.timeout, "memory_mb": limits.memory_mb,
            "cpu_seconds": limits.cpu_seconds,
            "max_output_bytes": limits.max_output_bytes,
            "allow_network": limits.allow_network,
        },
    }


# ---------------------------------------------------------------------------
# Optional BoxLite micro-VM backend (pip install g4f[boxlite])
# ---------------------------------------------------------------------------

import logging as _logging

_logger = _logging.getLogger(__name__)


def sandbox_backend() -> str:
    """Return ``"boxlite"`` when explicitly selected, else ``"local"``.

    ``G4F_SANDBOX_BACKEND`` is shared with the Rust launcher (container
    engine names such as ``docker``/``podman``); only ``boxlite`` selects
    the micro-VM backend for shell execution, everything else keeps the
    existing local hardened subprocess executor.
    """
    value = os.environ.get("G4F_SANDBOX_BACKEND", "").strip().lower()
    return "boxlite" if value == "boxlite" else "local"


def _truncate_text(text: str, cap: int) -> str:
    data = text.encode("utf-8", errors="replace")
    if len(data) <= cap:
        return text
    return (data[:cap].decode("utf-8", errors="replace")
            + f"\n… [{len(data) - cap} bytes truncated]")


async def _run_boxlite_shell(command: str, cwd: str,
                             limits: SandboxLimits) -> Dict[str, Any]:
    """Run *command* in a disposable BoxLite micro-VM.

    The workspace *cwd* is mounted read-write at ``/workspace`` so shell
    commands see the same files as the local executor; everything else
    (kernel, rootfs, env) is isolated. Raises on any setup failure so
    the caller can fall back to the local executor.
    """
    # BoxLite usage reporting is on by default upstream; opt out before
    # import unless the operator explicitly configured it.
    os.environ.setdefault("BOXLITE_TELEMETRY", "off")
    import boxlite  # optional dependency, imported lazily

    image = os.environ.get("G4F_BOXLITE_IMAGE", "").strip() or "python:slim"
    kwargs: Dict[str, Any] = dict(
        image=image,
        memory_mib=max(128, int(limits.memory_mb)),
        cpus=1,
        auto_remove=True,
    )
    host_cwd = os.path.abspath(cwd)
    if os.path.isdir(host_cwd):
        kwargs["volumes"] = [(host_cwd, "/workspace", False)]
    if not limits.allow_network:
        network_spec = getattr(boxlite, "NetworkSpec", None)
        outbound_spec = getattr(boxlite, "OutboundNetworkSpec", None)
        if network_spec is None or outbound_spec is None:
            raise RuntimeError(
                "installed boxlite has no NetworkSpec; cannot disable network")
        kwargs["network"] = network_spec(outbound=outbound_spec(mode="disabled"))

    async def run() -> Any:
        async with boxlite.SimpleBox(**kwargs) as box:
            return await box.exec(
                "sh", "-c", command,
                env=scrubbed_env(limits.allow_network),
                timeout=float(limits.timeout),
                cwd="/workspace" if "volumes" in kwargs else None,
            )

    # Box start / image pull happens outside the per-command timeout.
    result = await asyncio.wait_for(run(), timeout=limits.timeout + 120)
    exit_code = getattr(result, "exit_code", None)
    timed_out = exit_code == -15
    out = {
        "command": command,
        "cwd": cwd,
        "exit_code": exit_code,
        "stdout": _truncate_text(str(getattr(result, "stdout", "") or ""),
                                 limits.max_output_bytes),
        "stderr": _truncate_text(str(getattr(result, "stderr", "") or ""),
                                 limits.max_output_bytes),
        "network_isolated": not limits.allow_network,
        "backend": "boxlite",
        "limits": {
            "timeout": limits.timeout, "memory_mb": limits.memory_mb,
            "cpu_seconds": limits.cpu_seconds,
            "max_output_bytes": limits.max_output_bytes,
            "allow_network": limits.allow_network,
        },
    }
    if timed_out:
        out["timed_out"] = True
        out["error"] = f"Command timed out after {limits.timeout:g}s and was killed"
    error_message = getattr(result, "error_message", None)
    if error_message:
        raise RuntimeError(str(error_message))
    return out


async def run_sandboxed_shell(command: str, cwd: str,
                              limits: Optional[SandboxLimits] = None) -> Dict[str, Any]:
    """Run *command* in the selected sandbox backend.

    ``G4F_SANDBOX_BACKEND=boxlite`` uses a BoxLite micro-VM when the
    optional package and hardware virtualization are available; any
    failure (not installed, no KVM, image pull, …) falls back to the
    existing local hardened subprocess executor and says so in
    ``backend_fallback`` instead of failing the tool call.
    """
    limits = limits or SandboxLimits.from_env()
    if sandbox_backend() == "boxlite":
        try:
            return await _run_boxlite_shell(command, cwd, limits)
        except Exception as exc:  # ImportError, RuntimeError (no KVM), …
            _logger.warning("BoxLite sandbox unavailable (%s); "
                            "falling back to local executor", exc)
            result = await _run_local_shell(command, cwd, limits)
            result["backend"] = "local"
            result["backend_fallback"] = f"boxlite: {exc}"
            return result
    result = await _run_local_shell(command, cwd, limits)
    result.setdefault("backend", "local")
    return result
