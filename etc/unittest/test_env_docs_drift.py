"""``docs/environment-variables.md`` must not drift from the code.

The doc claims to list every ``G4F_*`` environment variable read by the
Python package, the bundled projects/tools, the launchers and the
``bin/`` scripts. It drifted within days of being written: ``g4f cmd``
(``G4F_CMD_*``) and the OpenAI-template models cache
(``G4F_MODELS_CACHE_*``) landed undocumented, and the extensionless
``bin/sandbox-*`` scripts and the Go launcher were never covered at
all. This test scans the source tree (no network, no git) and checks
both directions: every ``G4F_*`` name in code is documented, and every
documented name still exists in code.

Names that merely look like environment variables (a dict, a Java/JS
constant, an iptables chain) are allowlisted below with their reason;
anything new must be documented or added there deliberately.
"""

from __future__ import annotations

import os
import re
import unittest
from pathlib import Path
from typing import Iterator

__all__ = ["TestEnvDocsDrift"]

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "environment-variables.md"

# A G4F_* name not preceded/followed by a word character, so
# WS_BRIDGE_G4F_* and _ALLOWED_G4F_SUBPATHS do not match, and prefix
# strings like "G4F_TURN_" / documented G4F_BROWSER_* do not either.
TOKEN = re.compile(r"(?<![A-Z0-9_])G4F_[A-Z0-9]+(?:_[A-Z0-9]+)*(?![A-Z0-9_])")

CODE_SUFFIXES = {".py", ".rs", ".sh", ".js", ".ts", ".java", ".kt", ".go"}
SKIP_DIRS = {".git", "__pycache__", "node_modules", "generated_media", ".venv", "dist"}

# G4F_* identifiers in code that are not environment variables.
NOT_ENV_VARS = {
    "G4F_GO_BINARIES",  # dict in projects/android/prepare_prebuilt.py
    "G4F_INSTALL_COMMAND",  # Java constant in ContainerManager.java
    "G4F_KEY_TABLE",  # JS constant in bin/novnc-brand.sh
    "G4F_SANDBOX_EGRESS",  # iptables chain name in bin/sandbox-firewall.sh
}

# Documented names built dynamically in code, so the literal name never
# appears: g4f/api/model_routing.py reads
# f"G4F_CLAUDE_{tier.upper()}_MODEL" / "..._PROVIDER".
DYNAMIC_VARS = {
    f"G4F_CLAUDE_{tier}_{kind}"
    for tier in ("FABLE", "OPUS", "SONNET", "HAIKU")
    for kind in ("MODEL", "PROVIDER")
}


def _source_files(directory: Path) -> Iterator[Path]:
    """Files of this repository: no build output, no nested checkouts.

    A local g4f.dev clone or a g4f-go/dist build is not part of the
    repository, but would be scanned as if it were.
    """
    for current, dirs, files in os.walk(directory):
        dirs[:] = [
            name for name in dirs
            if name not in SKIP_DIRS and not Path(current, name, ".git").exists()
        ]
        yield from (Path(current, name) for name in files)


def _is_code_file(path: Path) -> bool:
    rel = path.relative_to(ROOT)
    if any(part in SKIP_DIRS for part in rel.parts):
        return False
    # Test files may invent names; the runner is the one documented
    # exception (G4F_TEST_WORKERS). This file is excluded with them, so
    # its allowlists cannot mask drift.
    if rel.parts[:2] == ("etc", "unittest"):
        return rel.name == "run.py"
    if path.name.endswith("_test.go"):
        return False
    if path.suffix in CODE_SUFFIXES:
        return True
    # Extensionless scripts (bin/sandbox-cli, ...) and Dockerfiles.
    if rel.parts[0] == "bin" and path.suffix == "":
        return True
    return path.name.startswith("Dockerfile")


def _code_tokens() -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for path in _source_files(ROOT):
        if not _is_code_file(path):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for token in TOKEN.findall(text):
            found.setdefault(token, set()).add(str(path.relative_to(ROOT)))
    return found


class TestEnvDocsDrift(unittest.TestCase):
    def test_env_docs_match_code(self) -> None:
        documented = set(TOKEN.findall(DOC.read_text(encoding="utf-8")))
        code = _code_tokens()

        undocumented = {
            name: sorted(files)
            for name, files in sorted(code.items())
            if name not in documented and name not in NOT_ENV_VARS
        }
        self.assertEqual(
            undocumented,
            {},
            "G4F_* names in code but not in docs/environment-variables.md "
            "(document them, or allowlist in NOT_ENV_VARS if they are not "
            f"environment variables): {undocumented}",
        )

        stale = sorted(
            name
            for name in documented
            if name not in code and name not in DYNAMIC_VARS
        )
        self.assertEqual(
            stale,
            [],
            "G4F_* names documented in docs/environment-variables.md but "
            f"not found in code (removed or renamed?): {stale}",
        )

    def test_dynamic_claude_tier_vars_are_really_dynamic(self) -> None:
        # The DYNAMIC_VARS allowlist is only honest while the f-string
        # construction it excuses still exists.
        routing = (ROOT / "g4f" / "api" / "model_routing.py").read_text(
            encoding="utf-8"
        )
        self.assertIn('f"G4F_CLAUDE_{tier.upper()}_MODEL"', routing)
        self.assertIn('f"G4F_CLAUDE_{tier.upper()}_PROVIDER"', routing)


if __name__ == "__main__":
    unittest.main()
