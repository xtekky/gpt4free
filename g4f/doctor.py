"""``g4f doctor``: read-only installation diagnostics.

Standard-library only, so it also runs in a minimum-dependencies
environment where the very problem being diagnosed may be a missing
optional package. Nothing here creates directories, writes files or
touches the network, and environment variables are reported by
presence only -- values (secrets, proxy credentials) never appear in
the output, in either the human or the JSON form.

Checks: Python/g4f version, core dependencies, optional extras,
provider-registry sanity (list only by default; ``--providers`` also
imports every registered provider), environment-variable presence,
proxy/network configuration presence and config paths.

Exit codes (see :func:`exit_code`): 0 when no check failed, 1 when at
least one check is an error (or, with ``--strict``, a warning).
"""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlsplit

__all__ = [
    "Check",
    "DoctorReport",
    "run_doctor",
    "format_report",
    "exit_code",
    "CORE_DEPENDENCIES",
    "OPTIONAL_EXTRAS",
    "ENVIRONMENT_VARIABLES",
    "PROXY_VARIABLES",
]

# (distribution name, import name) for the hard dependencies in
# pyproject.toml [project] dependencies.
CORE_DEPENDENCIES: Tuple[Tuple[str, str], ...] = (
    ("requests", "requests"),
    ("aiohttp", "aiohttp"),
    ("brotli", "brotli"),
    ("pycryptodome", "Crypto"),
    ("nest-asyncio2", "nest_asyncio2"),
)

# Extra name -> (distribution, import) pairs that prove it is usable.
# Mirrors [project.optional-dependencies]; a missing extra is fine
# (info), a half-installed one is a warning worth surfacing.
OPTIONAL_EXTRAS: Dict[str, Tuple[Tuple[str, str], ...]] = {
    "api": (("fastapi", "fastapi"), ("uvicorn", "uvicorn"), ("websockets", "websockets")),
    "gui": (("flask", "flask"), ("werkzeug", "werkzeug"), ("beautifulsoup4", "bs4"), ("pillow", "PIL")),
    "search": (("beautifulsoup4", "bs4"), ("pillow", "PIL"), ("ddgs", "ddgs")),
    "image": (("pillow", "PIL"), ("cairosvg", "cairosvg"), ("beautifulsoup4", "bs4")),
    "files": (("beautifulsoup4", "bs4"), ("markitdown", "markitdown")),
    "local": (("gpt4all", "gpt4all"),),
    "media": (("yt-dlp", "yt_dlp"),),
    "markitdown-lite": (("pypdf", "pypdf"), ("yt-dlp", "yt_dlp")),
    "prompts": (("jinja2", "jinja2"),),
    "export": (("rich", "rich"),),
    "tray": (("pystray", "pystray"), ("pillow", "PIL")),
    "tracing": (("langfuse", "langfuse"),),
    "wasmtime": (("wasmtime", "wasmtime"), ("numpy", "numpy")),
    "duckduckgo": (("pythonmonkey", "pythonmonkey"),),
}

# (name, is_secret). Presence only; the value is never read into the
# report. Names are documented in docs/environment-variables.md.
ENVIRONMENT_VARIABLES: Tuple[Tuple[str, bool], ...] = (
    ("G4F_API_KEY", True),
    ("G4F_SPACE_API_KEY", True),
    ("G4F_DISABLE_CUSTOM_API_KEY", False),
    ("G4F_MODEL", False),
    ("G4F_PROVIDER", False),
    ("G4F_TIMEOUT", False),
    ("G4F_STREAM_TIMEOUT", False),
    ("G4F_DEBUG", False),
    ("G4F_VERSION", False),
    ("G4F_NO_VERSION_CHECK", False),
    ("G4F_CONFIG_DIR", False),
    ("G4F_CACHE_DIR", False),
    ("G4F_DIR", False),
    ("G4F_CA_BUNDLE", False),
    ("G4F_BROWSER_HOST", False),
    ("G4F_BROWSER_PORT", False),
    ("G4F_BROWSER_HEADLESS", False),
    ("G4F_BROWSER_EXECUTABLE_PATH", False),
    ("G4F_MCP_SAFE_MODE", False),
    ("G4F_STORE_REQUESTS", False),
)

PROXY_VARIABLES: Tuple[str, ...] = (
    "G4F_PROXY",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "NO_PROXY",
    "no_proxy",
)

MIN_PYTHON: Tuple[int, int] = (3, 10)

SpecFinder = Callable[[str], Optional[Any]]


@dataclass
class Check:
    id: str
    category: str
    status: str  # "ok" | "info" | "warn" | "error"
    message: str
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "category": self.category,
            "status": self.status,
            "message": self.message,
            "details": self.details,
        }


@dataclass
class DoctorReport:
    checks: List[Check]

    @property
    def summary(self) -> Dict[str, int]:
        counts = {"ok": 0, "info": 0, "warn": 0, "error": 0}
        for check in self.checks:
            counts[check.status] = counts.get(check.status, 0) + 1
        return counts

    @property
    def ok(self) -> bool:
        return self.summary["error"] == 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "summary": self.summary,
            "checks": [check.to_dict() for check in self.checks],
        }


def exit_code(report: DoctorReport, strict: bool = False) -> int:
    """0 = healthy, 1 = errors (or warnings too, with ``strict``)."""
    summary = report.summary
    if summary["error"]:
        return 1
    if strict and summary["warn"]:
        return 1
    return 0


def _package_version(distribution: str) -> Optional[str]:
    try:
        from importlib.metadata import PackageNotFoundError, version

        try:
            return version(distribution)
        except PackageNotFoundError:
            return None
    except Exception:
        return None


def _python_checks() -> List[Check]:
    version = sys.version_info
    version_text = platform.python_version()
    supported = (version.major, version.minor) >= MIN_PYTHON
    checks = [
        Check(
            id="python.version",
            category="python",
            status="ok" if supported else "error",
            message=(
                f"Python {version_text} ({platform.python_implementation()})"
                + ("" if supported else f" -- g4f needs >= {MIN_PYTHON[0]}.{MIN_PYTHON[1]}")
            ),
            details={
                "version": version_text,
                "implementation": platform.python_implementation(),
                "executable": sys.executable,
                "platform": platform.platform(),
                "minimum": f"{MIN_PYTHON[0]}.{MIN_PYTHON[1]}",
            },
        )
    ]
    try:
        from .version import utils

        g4f_version = utils.current_version
    except Exception as exc:  # diagnostics must survive a broken install
        checks.append(
            Check("g4f.version", "python", "error",
                  f"g4f version could not be determined: {type(exc).__name__}: {exc}")
        )
    else:
        checks.append(
            Check(
                id="g4f.version",
                category="python",
                status="ok" if g4f_version else "warn",
                message=f"g4f {g4f_version}" if g4f_version else "g4f version unknown (not installed?)",
                details={"version": g4f_version},
            )
        )
    return checks


def _find_spec(name: str) -> Any:
    """find_spec() that also reads a refused import as "not installed".

    The native build excludes some packages with an import hook that raises.
    """
    try:
        return importlib.util.find_spec(name)
    except ImportError:
        return None


def _dependency_checks(spec_finder: SpecFinder) -> List[Check]:
    checks: List[Check] = []
    for distribution, import_name in CORE_DEPENDENCIES:
        present = spec_finder(import_name) is not None
        version = _package_version(distribution) if present else None
        checks.append(
            Check(
                id=f"dependency.{distribution}",
                category="dependencies",
                status="ok" if present else "error",
                message=(
                    f"{distribution} {version or '(version unknown)'}"
                    if present
                    else f"{distribution} is missing (core dependency) -- pip install g4f"
                ),
                details={"distribution": distribution, "import": import_name,
                         "installed": present, "version": version},
            )
        )
    states = {
        extra: {
            distribution: spec_finder(import_name) is not None
            for distribution, import_name in packages
        }
        for extra, packages in OPTIONAL_EXTRAS.items()
    }
    # Extras share packages (Pillow comes with "gui", "image" and "tray"):
    # what a complete extra has brought along does not make another one
    # half installed.
    complete = {
        distribution
        for packages_state in states.values()
        if all(packages_state.values())
        for distribution in packages_state
    }
    for extra, packages_state in states.items():
        installed = [name for name, present in packages_state.items() if present]
        missing = [name for name, present in packages_state.items() if not present]
        if not missing:
            status, message = "ok", f"g4f[{extra}] installed"
        elif complete.issuperset(installed):
            status = "info"
            message = f"g4f[{extra}] not installed (optional)"
        else:
            status = "warn"
            message = (
                f"g4f[{extra}] partially installed, missing: {', '.join(missing)}"
                f" -- pip install \"g4f[{extra}]\""
            )
        checks.append(
            Check(
                id=f"extra.{extra}",
                category="extras",
                status=status,
                message=message,
                details={"extra": extra, "installed": installed, "missing": missing},
            )
        )
    return checks


def _registry_checks(
    registry: Optional[Tuple[Sequence[str], Sequence[str]]],
    load_providers: bool,
) -> List[Check]:
    if registry is None:
        try:
            from .Provider import ProviderLoader

            names: Sequence[str] = list(ProviderLoader.names)
            extra: Sequence[str] = list(ProviderLoader.extra)
        except Exception as exc:
            return [
                Check("providers.registry", "providers", "error",
                      f"provider registry could not be imported: {type(exc).__name__}: {exc}")
            ]
    else:
        names, extra = registry

    def duplicates(values: Sequence[str]) -> List[str]:
        seen: set[str] = set()
        dupes: List[str] = []
        for value in values:
            if value in seen and value not in dupes:
                dupes.append(value)
            seen.add(value)
        return dupes

    def normalized(value: str) -> str:
        return value.lower().replace("-", "").replace("_", "")

    problems: List[str] = []
    if not names:
        problems.append("no providers registered")
    if any(not name or not name.strip() for name in names):
        problems.append("blank provider name registered")
    name_dupes = duplicates(names)
    if name_dupes:
        problems.append(f"duplicate provider names: {', '.join(sorted(name_dupes))}")
    norm_dupes = duplicates([normalized(name) for name in names])
    if norm_dupes:
        problems.append(f"provider names collide after normalization: {', '.join(sorted(norm_dupes))}")
    overlap = sorted(set(names) & set(extra))
    if overlap:
        problems.append(f"providers in both names and extra: {', '.join(overlap)}")
    extra_dupes = duplicates(extra)
    if extra_dupes:
        problems.append(f"duplicate extra provider names: {', '.join(sorted(extra_dupes))}")

    checks = [
        Check(
            id="providers.registry",
            category="providers",
            status="error" if problems else "ok",
            message=(
                "; ".join(problems)
                if problems
                else f"{len(names)} providers registered (+{len(extra)} extra)"
            ),
            details={"count": len(names), "extra_count": len(extra), "problems": problems},
        )
    ]

    if load_providers:
        from .Provider import ProviderLoader

        failures: Dict[str, str] = {}
        for name in names:
            try:
                if ProviderLoader.from_name(name) is None:
                    failures[name] = "resolved to None"
            except Exception as exc:
                failures[name] = f"{type(exc).__name__}: {exc}"
        checks.append(
            Check(
                id="providers.load",
                category="providers",
                status="warn" if failures else "ok",
                message=(
                    f"{len(names) - len(failures)}/{len(names)} providers import cleanly"
                    + (f"; failing: {', '.join(sorted(failures))}" if failures else "")
                ),
                details={"loaded": len(names) - len(failures),
                         "total": len(names), "failures": failures},
            )
        )
    return checks


def _environment_checks(environ: Mapping[str, str]) -> List[Check]:
    checks: List[Check] = []
    for name, secret in ENVIRONMENT_VARIABLES:
        value = environ.get(name)
        if value is None:
            state, status = "unset", "info"
        elif not value.strip():
            state, status = "empty", "info"
        else:
            state, status = "set", "ok"
        checks.append(
            Check(
                id=f"env.{name}",
                category="environment",
                status=status,
                message=f"{name} is {state}" + (" (value hidden)" if secret and state == "set" else ""),
                details={"name": name, "state": state, "secret": secret},
            )
        )
    return checks


def _proxy_checks(environ: Mapping[str, str]) -> List[Check]:
    checks: List[Check] = []
    any_proxy = False
    for name in PROXY_VARIABLES:
        value = environ.get(name)
        if value is None or not value.strip():
            checks.append(
                Check(f"network.{name}", "network", "info", f"{name} is not set",
                      {"name": name, "state": "unset" if value is None else "empty"})
            )
            continue
        if name.lower() == "no_proxy":
            # Host list, not a secret, but presence is all we report.
            checks.append(
                Check(f"network.{name}", "network", "ok", f"{name} is set",
                      {"name": name, "state": "set"})
            )
            continue
        any_proxy = True
        parts = urlsplit(value.strip())
        # Scheme and credential *presence* only: never host, user or password.
        # urlsplit("host:8080") reports scheme="host", so only known proxy
        # schemes with an authority count as a scheme at all.
        has_credentials = bool(parts.username or parts.password)
        scheme = parts.scheme.lower()
        if scheme not in ("http", "https", "socks4", "socks5", "socks5h") or not parts.netloc:
            scheme = ""
            has_credentials = "@" in value
        if scheme:
            status = "ok"
            message = f"{name} is set ({scheme} proxy" + (", with credentials)" if has_credentials else ")")
        else:
            status = "warn"
            message = f"{name} is set but has no URL scheme (expected e.g. http://host:port)"
        checks.append(
            Check(
                id=f"network.{name}",
                category="network",
                status=status,
                message=message,
                details={"name": name, "state": "set", "scheme": scheme or None,
                         "has_credentials": has_credentials},
            )
        )
    for name in ("G4F_CA_BUNDLE", "SSL_CERT_FILE"):
        value = environ.get(name)
        if value and value.strip():
            exists = Path(value.strip()).expanduser().is_file()
            checks.append(
                Check(
                    id=f"network.{name}",
                    category="network",
                    status="ok" if exists else "warn",
                    message=f"{name} points to an existing file" if exists
                    else f"{name} is set but the file does not exist",
                    details={"name": name, "state": "set", "exists": exists},
                )
            )
    if not any_proxy:
        checks.append(
            Check("network.proxy", "network", "info",
                  "no proxy configured (direct connections)", {"configured": False})
        )
    for tool in ("node", "git"):
        path = shutil.which(tool)
        checks.append(
            Check(
                id=f"tools.{tool}",
                category="network",
                status="ok" if path else "info",
                message=f"{tool} found at {path}" if path else f"{tool} not on PATH (optional)",
                details={"tool": tool, "path": path},
            )
        )
    return checks


def _path_check(check_id: str, label: str, path: Path) -> Check:
    exists = path.exists()
    is_dir = path.is_dir() if exists else False
    if exists:
        writable = os.access(path, os.W_OK)
        status = "ok" if is_dir and writable else "warn"
        message = f"{label}: {path} (exists" + (", writable)" if writable else ", not writable)")
        if not is_dir:
            message = f"{label}: {path} (exists but is not a directory)"
    else:
        parent = path.parent
        while not parent.exists() and parent != parent.parent:
            parent = parent.parent
        writable = os.access(parent, os.W_OK)
        status = "info" if writable else "warn"
        message = f"{label}: {path} (does not exist yet" + (")" if writable else ", parent not writable)")
    return Check(
        id=check_id,
        category="paths",
        status=status,
        message=message,
        details={"path": str(path), "exists": exists, "is_dir": is_dir, "writable": writable},
    )


def _path_checks(environ: Mapping[str, str]) -> List[Check]:
    try:
        from .config import CUSTOM_COOKIES_DIR, get_config_dir

        config_dir = get_config_dir()
        custom_cookies = Path(CUSTOM_COOKIES_DIR)
    except Exception:
        config_dir = Path.home() / ".g4f"
        custom_cookies = Path("./har_and_cookies")
    cache_env = environ.get("G4F_CACHE_DIR")
    cache_dir = Path(cache_env).expanduser() if cache_env and cache_env.strip() else config_dir / "cache"
    cookies_dir = custom_cookies if custom_cookies.exists() else config_dir / "cookies"
    workspace_env = environ.get("G4F_DIR")
    workspace = (
        Path(workspace_env).expanduser()
        if workspace_env and workspace_env.strip()
        else Path.home() / ".g4f" / "workspace"
    )
    checks = [
        _path_check("paths.config_dir", "config dir", config_dir),
        _path_check("paths.cookies_dir", "cookies dir", cookies_dir),
        _path_check("paths.cache_dir", "cache dir", cache_dir),
        _path_check("paths.prompts_dir", "prompt templates dir", Path.home() / ".g4f" / "prompts"),
        _path_check("paths.workspace", "workspace (G4F_DIR)", workspace),
    ]
    # Free space on the config filesystem: a full disk breaks caches,
    # cookie stores and local models in ways that look like provider bugs.
    probe = config_dir
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        usage = shutil.disk_usage(str(probe))
    except OSError:
        usage = None
    if usage is not None:
        free_gb = usage.free / (1024 ** 3)
        checks.append(
            Check(
                id="paths.disk_space",
                category="paths",
                status="warn" if free_gb < 0.5 else "ok",
                message=f"{free_gb:.1f} GiB free on the config filesystem ({probe})",
                details={"path": str(probe), "free_bytes": usage.free, "total_bytes": usage.total},
            )
        )
    return checks


def run_doctor(
    environ: Optional[Mapping[str, str]] = None,
    load_providers: bool = False,
    spec_finder: Optional[SpecFinder] = None,
    registry: Optional[Tuple[Sequence[str], Sequence[str]]] = None,
) -> DoctorReport:
    """Run all checks. Read-only; never prints or leaks secret values."""
    env: Mapping[str, str] = os.environ if environ is None else environ
    finder: SpecFinder = _find_spec if spec_finder is None else spec_finder
    checks: List[Check] = []
    checks.extend(_python_checks())
    checks.extend(_dependency_checks(finder))
    checks.extend(_registry_checks(registry, load_providers))
    checks.extend(_environment_checks(env))
    checks.extend(_proxy_checks(env))
    checks.extend(_path_checks(env))
    return DoctorReport(checks=checks)


_MARKS = {"ok": "ok  ", "info": "info", "warn": "warn", "error": "FAIL"}


def format_report(report: DoctorReport) -> str:
    lines: List[str] = []
    category = ""
    for check in report.checks:
        if check.category != category:
            category = check.category
            lines.append(f"\n{category}:")
        lines.append(f"  [{_MARKS.get(check.status, check.status)}] {check.message}")
    summary = report.summary
    lines.append(
        f"\nsummary: {summary['ok']} ok, {summary['info']} info, "
        f"{summary['warn']} warnings, {summary['error']} errors"
    )
    lines.append("result: healthy" if report.ok else "result: problems found (see FAIL lines)")
    return "\n".join(lines).lstrip("\n") + "\n"
