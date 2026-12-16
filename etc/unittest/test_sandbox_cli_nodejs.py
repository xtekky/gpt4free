"""The `nodejs` tool installs the newest Node.js release, not Debian's older one."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CLI = ROOT / "bin" / "sandbox-cli"
# bin/sandbox-cli is the only tracked copy. The Android container bin/ and
# the g4f-go polli embed are generated from bin/ at build time (Gradle's
# copyContainerBinAssets / g4f-go/sync-assets.sh) and gitignored, so they
# only exist on disk after a build has run.
GENERATED_COPIES = (
    ROOT / "projects" / "android" / "app" / "src" / "main" / "assets"
    / "container" / "bin" / "sandbox-cli",
    ROOT / "g4f-go" / "polli" / "assets" / "sandbox-cli",
)
MENU_ENTRY = ROOT / "docker" / "sandbox-menu" / "g4f-sandbox-nodejs.desktop"


class TestSandboxCliNodejs(unittest.TestCase):
    def run_cli(self, *arguments):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            env = os.environ.copy()
            env["HOME"] = str(home)
            env["G4F_SANDBOX_ENV"] = str(home / "missing-settings")
            env["SANDBOX_SYSTEM_BIN_DIR"] = str(home / "bin")
            env.pop("G4F_PROXY", None)
            (home / "bin").mkdir()
            return subprocess.run(
                [str(CLI), *arguments], env=env, capture_output=True,
                text=True, timeout=10,
            )

    def test_list_publishes_nodejs_in_the_g4f_group(self):
        result = self.run_cli("list")
        self.assertEqual(result.returncode, 0, result.stderr)
        group = None
        entries = {}
        for line in result.stdout.splitlines():
            if not line.strip():
                continue
            if not line.startswith(" "):
                group = line.strip()
            elif group == "g4f":
                entries[line.strip().split()[0]] = line.strip()
        self.assertIn("nodejs", entries)
        self.assertIn("newest Node.js", entries["nodejs"])

    def test_help_and_usage_mention_nodejs(self):
        result = self.run_cli("help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("sandbox-cli nodejs", result.stdout)
        self.assertIn("sandbox-cli ensure_nodejs", result.stdout)

    def test_freeflow_gets_a_version_aware_nodejs_installer(self):
        source = CLI.read_text(encoding="utf-8")
        self.assertIn("nodejs_is_freeflow_ready()", source)
        self.assertIn("ensure_nodejs()", source)
        self.assertIn('Node.js >=22.19 and npm are required by freeflow', source)
        # freeflow needs type stripping (>=22.19), so the npm-only ensure_node
        # check is not enough when Debian ships an older nodejs.
        freeflow = source[source.index("ensure_freeflow_api() {"):]
        freeflow = freeflow[:freeflow.index("show_freeflow_access()")]
        self.assertIn("ensure_nodejs", freeflow)
        self.assertNotIn("    ensure_node\n", freeflow)
        start = source[source.index("start_freeflow_api() {"):]
        start = start[:start.index("\n}\n", start.index("start_freeflow_api() {"))]
        self.assertIn("ensure_nodejs", start)
        self.assertIn("ensure_nodejs|ensure-nodejs)", source)

    def test_freeflow_ready_version_matches_type_stripping_support(self):
        source = CLI.read_text(encoding="utf-8")
        function = source[
            source.index("nodejs_is_freeflow_ready()"):
            source.index("\n}\n", source.index("nodejs_is_freeflow_ready()"))
        ] + "\n}\n"
        script = (
            'have() { command -v "$1" >/dev/null 2>&1; }\n'
            + function
            + "nodejs_is_freeflow_ready\n"
        )
        cases = {
            "v22.19.0": 0,
            "v24.0.0": 0,
            "v22.18.9": 1,
            "v20.11.1": 1,
        }
        with tempfile.TemporaryDirectory() as directory:
            bindir = Path(directory)
            for version, expected in cases.items():
                (bindir / "node").write_text(
                    "#!/bin/sh\necho %s\n" % version, encoding="utf-8")
                (bindir / "npm").write_text(
                    "#!/bin/sh\necho 10.0.0\n", encoding="utf-8")
                (bindir / "node").chmod(0o755)
                (bindir / "npm").chmod(0o755)
                env = os.environ.copy()
                env["PATH"] = "%s:%s" % (bindir, env.get("PATH", ""))
                result = subprocess.run(
                    ["bash", "-c", script], env=env, capture_output=True,
                    text=True, timeout=10,
                )
                self.assertEqual(
                    result.returncode, expected,
                    "%s: %s" % (version, result.stderr),
                )

    def test_installer_uses_current_release_with_apt_fallback(self):
        source = CLI.read_text(encoding="utf-8")
        for needle in (
            'NODEJS_SETUP_URL="${NODEJS_SETUP_URL:-https://deb.nodesource.com/setup_current.x}"',
            "install_nodejs_latest()",
            'bash -c \'set -o pipefail; curl -fsSL "$1" | bash -\'',
            "apt-get install -y -qq nodejs",
            "falling back to Debian's nodejs/npm packages",
            "nodejs)",
            'launch "Node.js (latest)" node',
        ):
            with self.subTest(needle=needle):
                self.assertIn(needle, source)

        block = source[source.index("ensure_node() {"):source.index("ensure_npm()")]
        self.assertIn("install_nodejs_latest", block)
        self.assertIn("apt-get install -y -qq nodejs npm", block)

    def test_every_cli_copy_has_the_nodejs_tool(self):
        source = CLI.read_bytes()
        self.assertIn(b"install_nodejs_latest()", source)

        # Android: copyContainerBinAssets copies all of bin/ (sandbox-cli
        # included) into the container assets before every build.
        gradle = (ROOT / "projects" / "android" / "app"
                  / "build.gradle").read_text(encoding="utf-8")
        copy_task = gradle[gradle.index("task copyContainerBinAssets"):]
        copy_task = copy_task[:copy_task.index("\n}\n")]
        self.assertIn('from("${rootDir}/../../bin")', copy_task)
        self.assertIn('include "*"', copy_task)
        self.assertIn('into("src/main/assets/container/bin")', copy_task)
        self.assertIn("preBuild.dependsOn copyG4fAssets, copyContainerBinAssets",
                      gradle)

        # g4f-go: sync-assets.sh regenerates the polli embed from bin/, and
        # assets.go embeds exactly that generated file.
        sync = (ROOT / "g4f-go" / "sync-assets.sh").read_text(encoding="utf-8")
        self.assertIn("    sandbox-cli\n", sync)
        self.assertIn('cp "$REPO/bin/$name" "$DEST/$name"', sync)
        self.assertIn('DEST="$HERE/polli/assets"', sync)
        assets_go = (ROOT / "g4f-go" / "polli" / "assets.go").read_text(
            encoding="utf-8")
        self.assertIn("//go:embed assets/sandbox-cli", assets_go)

        # A generated copy left on disk by a previous build must not be a
        # stale, pre-nodejs version of the script.
        for path in GENERATED_COPIES:
            if path.exists():
                with self.subTest(copy=str(path.relative_to(ROOT))):
                    self.assertEqual(path.read_bytes(), source,
                                     "generated sandbox-cli copy is out of sync")

    def test_desktop_menu_entry_opens_the_installer(self):
        content = MENU_ENTRY.read_text(encoding="utf-8")
        self.assertIn("--disable-server", content)
        self.assertIn('--command="/usr/local/bin/sandbox-cli nodejs"', content)
        self.assertIn("Name=Latest Node.js", content)
        readme = (ROOT / "docker" / "sandbox-menu" / "README.md").read_text(
            encoding="utf-8")
        self.assertIn("| `nodejs`", readme)


if __name__ == "__main__":
    unittest.main()
