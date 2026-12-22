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
  for diagnostics and for callers that deliberately opt in, e.g. the
  OpenCode harness writing ``G4F_MCP_SHELL=1`` into the config of the
  local stdio MCP server it launches inside a sandbox.

All detection is passive (marker files, ``/proc`` cgroup data and well-known
environment variables) — no subprocesses are spawned.

Environment overrides:

- ``G4F_SANDBOX=1|0``       — force the sandbox detection result
- ``G4F_MCP_SAFE_MODE=1|0`` — force safe mode on / off (default: on)
- ``G4F_MCP_SHELL=1|0``     — opt in to the ``shell_execute`` tool
  (default: off; also set ``G4F_API_KEY`` before exposing it on a network)
"""

from __future__ import annotations

import os
from typing import List, Optional, Tuple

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
