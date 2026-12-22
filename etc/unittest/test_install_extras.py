import re
import unittest
from pathlib import Path

try:
    import tomllib
except ImportError:  # Python 3.10
    tomllib = None

ROOT = Path(__file__).resolve().parents[2]

# Packages whose only distribution is an sdist with a build step that needs
# Node.js/npm. In "g4f[all]" (or requirements.txt) one of them makes the whole
# install fail on machines without Node.js, e.g. Windows and the g4f.exe
# launcher (issue #3649). pythonmonkey needs pminit, which builds with npm.
NEEDS_NPM = {"pythonmonkey", "pminit"}


def names(requirements):
    out = set()
    for line in requirements:
        line = line.split("#", 1)[0].strip()
        if line:
            out.add(re.split(r"[\s\[<>=!~;]", line, maxsplit=1)[0].lower().replace("_", "-"))
    return out


@unittest.skipIf(tomllib is None, "tomllib needs Python 3.11+")
class InstallExtrasTest(unittest.TestCase):
    def setUp(self):
        with open(ROOT / "pyproject.toml", "rb") as f:
            self.extras = tomllib.load(f)["project"]["optional-dependencies"]

    def test_all_installs_without_nodejs(self):
        self.assertFalse(names(self.extras["all"]) & NEEDS_NPM)
        self.assertFalse(names(self.extras["slim"]) & NEEDS_NPM)

    def test_requirements_install_without_nodejs(self):
        lines = (ROOT / "requirements.txt").read_text().splitlines()
        self.assertFalse(names(lines) & NEEDS_NPM)

    def test_duckduckgo_extra_keeps_pythonmonkey_available(self):
        self.assertIn("pythonmonkey", names(self.extras["duckduckgo"]))
