from __future__ import annotations

import os
from os import environ
from functools import cached_property, lru_cache
from typing import Any

from .errors import VersionNotFoundError
from .config import PACKAGE_NAME, GITHUB_REPOSITORY
from . import debug

# Default request timeout (seconds)
REQUEST_TIMEOUT = 5


@lru_cache(maxsize=1)
def get_pypi_version(package_name: str) -> str:
    """
    Retrieves the latest version of a package from PyPI.

    Raises:
        VersionNotFoundError: If there is a network or parsing error.
    """
    try:
        import requests

        response = requests.get(
            f"https://pypi.org/pypi/{package_name}/json", timeout=REQUEST_TIMEOUT
        )
        response.raise_for_status()
        return str(response.json()["info"]["version"])
    except Exception as e:
        raise VersionNotFoundError(
            f"Failed to get PyPI version for '{package_name}'"
        ) from e


@lru_cache(maxsize=1)
def get_github_version(repo: str) -> str:
    """
    Retrieves the latest release version from a GitHub repository.

    Raises:
        VersionNotFoundError: If there is a network or parsing error.
    """
    try:
        import requests

        response = requests.get(
            f"https://api.github.com/repos/{repo}/releases/latest",
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        data = response.json()
        if "tag_name" not in data:
            raise VersionNotFoundError(
                f"No tag_name found in latest GitHub release for '{repo}'"
            )
        return str(data["tag_name"])
    except Exception as e:
        raise VersionNotFoundError(
            f"Failed to get GitHub release version for '{repo}'"
        ) from e


def get_git_version() -> str | None:
    """Return latest Git tag if available, else None."""
    # Deferred: subprocess is only needed for this fallback, and this
    # module is imported by ``import g4f``.
    from subprocess import check_output, CalledProcessError, PIPE

    try:
        return check_output(
            ["git", "describe", "--tags", "--abbrev=0"], text=True, stderr=PIPE
        ).strip()
    except (CalledProcessError, FileNotFoundError, ImportError):
        pass

    try:
        git_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".git")
        packed_refs = os.path.join(git_dir, "packed-refs")
        if os.path.isfile(packed_refs):
            with open(packed_refs, "r", encoding="utf-8") as f:
                tags = []
                for line in f:
                    line = line.strip()
                    if line.startswith("#") or not line:
                        continue
                    parts = line.split()
                    if len(parts) == 2 and parts[1].startswith("refs/tags/"):
                        tag = parts[1].removeprefix("refs/tags/")
                        if not tag.endswith("^{}"):
                            tags.append(tag)
                if tags:
                    return tags[-1]
        tags_dir = os.path.join(git_dir, "refs", "tags")
        if os.path.isdir(tags_dir):
            tag_files = sorted(os.listdir(tags_dir))
            if tag_files:
                return tag_files[-1]
    except Exception:
        pass
    return None


class VersionUtils:
    """
    Utility class for managing and comparing package versions of 'g4f'.
    """

    @cached_property
    def current_version(self) -> str | None:
        """
        Returns the current installed version of g4f from:
        - debug override
        - environment variable (Docker)
        - package metadata
        - git tags
        """
        if debug.version:
            return debug.version

        version_env = environ.get("G4F_VERSION")
        if version_env:
            return version_env

        try:
            from importlib.metadata import (
                version as get_package_version,
                PackageNotFoundError,
            )

            pkg_version = get_package_version(PACKAGE_NAME)
            if pkg_version and not pkg_version.startswith("0.0.0"):
                return pkg_version
        except ImportError:
            pass
        except PackageNotFoundError:
            pass

        git_version = get_git_version()
        if git_version:
            return git_version

        try:
            from importlib.metadata import (
                version as get_package_version,
                PackageNotFoundError,
            )

            return get_package_version(PACKAGE_NAME)
        except (ImportError, PackageNotFoundError):
            pass

        return None

    @property
    def latest_version(self) -> str | None:
        """
        Returns the latest available version of g4f.
        If not installed via PyPI, falls back to GitHub releases.
        Set G4F_NO_VERSION_CHECK=1 to skip the network lookup (offline or
        embedded environments such as the Android app).
        """
        if environ.get("G4F_NO_VERSION_CHECK", "").strip().lower() not in (
            "", "0", "false", "no",
        ):
            return self.current_version
        try:
            try:
                from importlib.metadata import (
                    version as get_package_version,
                    PackageNotFoundError,
                )

                get_package_version(PACKAGE_NAME)
            except (ImportError, PackageNotFoundError):
                return get_github_version(GITHUB_REPOSITORY)
            return get_pypi_version(PACKAGE_NAME)
        except Exception:
            return self.current_version

    @cached_property
    def latest_version_cached(self) -> str | None:
        return self.latest_version

    def check_version(self, silent: bool = False) -> bool:
        """
        Checks if the current version is up-to-date.
        Returns:
            bool: True if current version is the latest, False otherwise.
        """
        try:
            current = self.current_version
            latest = self.latest_version
            up_to_date = current == latest
            if not silent:
                if up_to_date:
                    print(f"g4f is up-to-date (version {current}).")
                else:
                    print(
                        f"New g4f version available: {latest} "
                        f"(current: {current}) | pip install -U g4f"
                    )
            return up_to_date
        except Exception as e:
            if not silent:
                print(f"Failed to check g4f version: {e}")
            return True  # Assume up-to-date if check fails


# Singleton instance
utils = VersionUtils()

# ``__version__`` resolves lazily on first access (PEP 562, cached in the
# module namespace so ``mock.patch`` behaves as before): resolving it
# eagerly imported ``importlib.metadata`` — and with it ``email``,
# ``zipfile``/``shutil`` and ``inspect`` — on every ``import g4f``, even
# though most importers never look at the version. ``utils.current_version``
# is unchanged for callers that ask for it directly.
__version__: str | None


def __getattr__(name: str) -> Any:
    if name == "__version__":
        value = utils.current_version
        globals()["__version__"] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | {"__version__"})


def get_user_agent() -> str:
    """User-Agent for API requests that identify as g4f: ``g4f/{version}``."""
    return f"g4f/{utils.current_version or 'unknown'}"

if __name__ == "__main__":
    v = utils.current_version or "unknown"
    print(f"g4f {v}")
