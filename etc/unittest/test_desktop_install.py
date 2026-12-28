"""Guard the shared desktop installer and generated Polli command assets."""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class TestSharedDesktopInstaller(unittest.TestCase):
    def test_installer_is_reused_by_polli_and_android(self):
        installer = (ROOT / "bin" / "install-desktop.sh").read_text(encoding="utf-8")
        self.assertTrue(installer.startswith("#!/bin/sh"))
        for needle in ("apt-get update -qq", "apt-get install -y --no-install-recommends",
                       "G4F_DESKTOP_REPAIR", "G4F_DESKTOP_NOVNC_ASSETS",
                       '"$NOVNC_ASSETS/vnc.html"', "rm -rf /usr/share/novnc",
                       "dpkg --configure -a"):
            with self.subTest(needle=needle):
                self.assertIn(needle, installer)

        polli = (ROOT / "bin" / "polli-sandbox-bootstrap.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn("/usr/local/bin/install-desktop.sh", polli)
        self.assertIn("G4F_DESKTOP_UPDATE_ATTEMPTS=1", polli)

        android = (ROOT / "projects" / "android" / "app" / "src" / "main"
                   / "assets" / "container" / "scripts" / "provision-desktop.sh")
        text = android.read_text(encoding="utf-8")
        self.assertIn("/g4f-bin/install-desktop.sh", text)
        self.assertIn(
            "G4F_DESKTOP_PACKAGES='xfce4 xfce4-terminal "
            "librsvg2-common adwaita-icon-theme-legacy "
            "tigervnc-standalone-server novnc "
            "dbus-x11 procps'", text
        )
        self.assertNotIn(" xterm'", text)
        catalog = json.loads((ROOT / "projects" / "android" / "app" / "src"
                              / "main" / "assets" / "container" / "catalog.json")
                             .read_text(encoding="utf-8"))
        self.assertNotIn("xterm", catalog["g4f"]["desktop_packages"])
        # xfce4 only recommends it, and XFCE hides every sandbox menu entry
        # while the terminal they run in is missing.
        self.assertIn("xfce4-terminal", catalog["g4f"]["desktop_packages"])
        self.assertIn("Xvnc startxfce4 xfce4-terminal", text)
        launcher = (android.parent / "g4f-desktop").read_text(encoding="utf-8")
        self.assertIn("G4F_DESKTOP_PACKAGES='xfce4-terminal librsvg2-common "
                      "adwaita-icon-theme-legacy'",
                      launcher)
        # Without the loader every SVG menu icon is a placeholder.
        self.assertIn("librsvg2-common", catalog["g4f"]["desktop_packages"])
        self.assertIn("/g4f-bin/fetch-icons.py", launcher)

        cli = (ROOT / "bin" / "sandbox-cli").read_text(encoding="utf-8")
        self.assertIn("/usr/local/bin/install-desktop.sh", cli)

    def test_go_embed_assets_are_generated_from_bin(self):
        sync = (ROOT / "g4f-go" / "sync-assets.sh").read_text(encoding="utf-8")
        self.assertIn('cp "$REPO/bin/$name" "$DEST/$name"', sync)
        for name in ("sandbox-cli", "polli-sandbox-bootstrap.sh",
                     "install-desktop.sh", "patch-xfce-menu.py",
                     "sandbox-discover", "sandbox-docs", "start-browser"):
            with self.subTest(name=name):
                self.assertIn(name, sync)
                self.assertTrue((ROOT / "bin" / name).is_file())

        assets = (ROOT / "g4f-go" / "polli" / "assets.go").read_text(encoding="utf-8")
        self.assertIn("//go:embed assets/install-desktop.sh", assets)
        self.assertIn("generated from bin/", assets)
        self.assertNotIn("tracked snapshots", assets)

        remote = (ROOT / "g4f-go" / "polli" / "remote.go").read_text(encoding="utf-8")
        self.assertIn('{"usr/local/bin/install-desktop.sh", installDesktopScript, 0o755}',
                      remote)

        gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
        self.assertIn("/g4f-go/polli/assets/", gitignore)
        self.assertNotIn("!/g4f-go/polli/assets/", gitignore)


class TestDesktopInstallLockContention(unittest.TestCase):
    """Simulate Heiner's novnc failure with stub apt/dpkg/groupadd.

    Sequence from the device log: novnc postinst groupadd dies on
    /etc/group.<pid> ("lock file already used", exit 82), the retry's
    dpkg --configure -a hits the same lock, then apt reports every
    package "already the newest version" and exits 0 while novnc is
    still unconfigured. The installer must pre-create the nova group,
    serialize provisioning with flock, and verify dpkg state instead of
    trusting apt's exit code.
    """

    STUBS = {
        # apt: update ok; first install unpacks then dies on the group
        # lock (unless nova was pre-created), later installs claim
        # "already newest" and exit 0 without configuring anything.
        "apt-get": """#!/bin/sh
case "$1" in
update) exit 0 ;;
install)
    if [ -n "$STUB_SLEEP" ]; then
        echo "start $$" >> "$STUB_STATE/order"
        sleep 1
        echo "end $$" >> "$STUB_STATE/order"
    fi
    case " $* " in *" ca-certificates "*) exit 0 ;; esac
    count=$(cat "$STUB_STATE/apt-installs" 2>/dev/null || echo 0)
    count=$((count + 1)); echo "$count" > "$STUB_STATE/apt-installs"
    if [ "$count" = 1 ] && [ ! -e "$STUB_STATE/nova-created" ] \\
        && ! grep -q '^nova:' "$G4F_DESKTOP_ETC_DIR/group"; then
        touch "$STUB_STATE/unpacked"
        touch "$G4F_DESKTOP_ETC_DIR/group.13898"
        echo "groupadd: cannot lock /etc/group; try again later." >&2
        echo "dpkg: error processing package novnc (--configure)" >&2
        exit 100
    fi
    if [ "$count" -gt 1 ]; then
        echo "novnc is already the newest version (1:1.6.0-2)."
    fi
    if [ ! -e "$STUB_STATE/configure-always-fails" ] && \\
        { [ -e "$STUB_STATE/nova-created" ] \\
        || grep -q '^nova:' "$G4F_DESKTOP_ETC_DIR/group"; }; then
        touch "$STUB_STATE/configured"
    fi
    exit 0 ;;
*) exit 0 ;;
esac
""",
        # dpkg --configure -a: fails while the account lock exists; in
        # "flaky" mode the first post-unpack configure recreates the
        # lock and dies like the device log, the next one succeeds.
        # In "groupadd-always-fails" mode (PRoot hardlink semantics,
        # device log 2026-12-26) every configure of an unpacked novnc
        # without an existing nova group recreates the lock failure,
        # even right after all lock files were deleted.
        "dpkg": """#!/bin/sh
[ -e "$STUB_STATE/configure-always-fails" ] && exit 82
if [ -e "$STUB_STATE/unpacked" ] \\
    && [ -e "$STUB_STATE/groupadd-always-fails" ] \\
    && [ ! -e "$STUB_STATE/nova-created" ] \\
    && ! grep -q '^nova:' "$G4F_DESKTOP_ETC_DIR/group"; then
    touch "$G4F_DESKTOP_ETC_DIR/group.2738"
    echo "Setting up novnc (1:1.6.0-2) ..." >&2
    echo "groupadd: /etc/group.2738: lock file already used (nlink: 1)" >&2
    echo "fatal: '/sbin/groupadd -g 101 nova' returned error code 10." >&2
    exit 82
fi
# Group present but user missing: postinst dies in useradd instead
# (device log after manual group creation, /etc/passwd.4537).
if [ -e "$STUB_STATE/unpacked" ] \\
    && [ -e "$STUB_STATE/groupadd-always-fails" ] \\
    && ! grep -q '^nova:' "$G4F_DESKTOP_ETC_DIR/passwd"; then
    touch "$G4F_DESKTOP_ETC_DIR/passwd.4537"
    echo "useradd: /etc/passwd.4537: lock file already used (nlink: 1)" >&2
    exit 82
fi
if [ -e "$G4F_DESKTOP_ETC_DIR/group.13898" ]; then
    echo "groupadd: /etc/group.13898: lock file already used" >&2
    exit 82
fi
if [ -e "$STUB_STATE/unpacked" ] && [ -e "$STUB_STATE/flaky-configure" ] \\
    && [ ! -e "$STUB_STATE/configure-failed" ]; then
    touch "$STUB_STATE/configure-failed"
    touch "$G4F_DESKTOP_ETC_DIR/group.13898"
    echo "Setting up novnc (1:1.6.0-2) ..." >&2
    echo "groupadd: cannot lock /etc/group; try again later." >&2
    exit 82
fi
[ -e "$STUB_STATE/unpacked" ] && touch "$STUB_STATE/configured"
exit 0
""",
        "dpkg-query": """#!/bin/sh
for arg in "$@"; do package=$arg; done
if [ "$package" = novnc ] && [ ! -e "$STUB_STATE/configured" ]; then
    printf 'install ok unpacked'
else
    printf 'install ok installed'
fi
""",
        "getent": """#!/bin/sh
case "$1" in
group)
    [ -e "$STUB_STATE/nova-created" ] && { echo 'nova:x:101:'; exit 0; }
    grep '^nova:' "$G4F_DESKTOP_ETC_DIR/group" && exit 0 ;;
passwd)
    [ -e "$STUB_STATE/nova-user-created" ] \\
        && { echo 'nova:x:100:101::/var/lib/nova:/bin/bash'; exit 0; }
    grep '^nova:' "$G4F_DESKTOP_ETC_DIR/passwd" && exit 0 ;;
esac
exit 2
""",
        "useradd": """#!/bin/sh
[ -e "$STUB_STATE/groupadd-fails" ] && exit 10
[ -e "$STUB_STATE/groupadd-always-fails" ] && exit 10
touch "$STUB_STATE/nova-user-created"
exit 0
""",
        "groupadd": """#!/bin/sh
[ -e "$STUB_STATE/groupadd-fails" ] && exit 10
[ -e "$STUB_STATE/groupadd-always-fails" ] && exit 10
[ -e "$G4F_DESKTOP_ETC_DIR/group.13898" ] && exit 10
touch "$STUB_STATE/nova-created"
exit 0
""",
    }

    def run_installer(self, state_flags=(), packages="xfce4 novnc",
                      concurrent=False):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        stub_bin = Path(tmp, "bin")
        stub_bin.mkdir()
        for name, body in self.STUBS.items():
            stub = stub_bin / name
            stub.write_text(body, encoding="utf-8")
            stub.chmod(0o755)
        etc = Path(tmp, "etc")
        etc.mkdir()
        (etc / "group").write_text("root:x:0:\n", encoding="utf-8")
        (etc / "group-").write_text("root:x:0:\n", encoding="utf-8")
        (etc / "passwd").write_text(
            "root:x:0:0:root:/root:/bin/bash\n", encoding="utf-8")
        (etc / "shadow").write_text("root:*:19000:0:99999:7:::\n",
                                    encoding="utf-8")
        (etc / "gshadow").write_text("root:*::\n", encoding="utf-8")
        state = Path(tmp, "state")
        state.mkdir()
        for flag in state_flags:
            (state / flag).touch()
        env = dict(os.environ)
        env.update({
            "PATH": f"{stub_bin}:{env['PATH']}",
            "STUB_STATE": str(state),
            "STUB_SLEEP": "1" if concurrent else "",
            "G4F_DESKTOP_REPAIR": "1",
            "G4F_DESKTOP_PACKAGES": packages,
            "G4F_DESKTOP_BINARIES": "sh",
            "G4F_DESKTOP_ETC_DIR": str(etc),
            "G4F_DESKTOP_VAR_DIR": str(Path(tmp, "var")),
            "G4F_DESKTOP_LOCK_FILE": str(Path(tmp, "provision.lock")),
            "G4F_DESKTOP_RETRY_SLEEP": "0",
            "G4F_DESKTOP_ACCOUNT_LOCK_WAIT": "0",
            "G4F_DESKTOP_UPDATE_ATTEMPTS": "1",
        })
        argv = ["sh", str(ROOT / "bin" / "install-desktop.sh")]
        if not concurrent:
            result = subprocess.run(argv, env=env, capture_output=True,
                                    text=True, timeout=60)
            return result, state, etc
        procs = [subprocess.Popen(argv, env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True)
                 for _ in range(2)]
        outputs = [proc.communicate(timeout=60)[0] for proc in procs]
        return (procs, outputs), state, etc

    def test_nova_group_precreated_despite_stale_lock(self):
        result, state, etc = self.run_installer()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((state / "nova-created").exists())
        self.assertTrue((state / "configured").exists())
        # Backup file is not a lock and must survive.
        self.assertTrue((etc / "group-").exists())

    def test_already_newest_does_not_hide_unconfigured_novnc(self):
        # groupadd keeps failing (device log); apt would say "already
        # newest" while novnc stays unconfigured. The installer must
        # drive novnc to configured (direct group append), not succeed
        # on apt's exit code alone.
        result, state, etc = self.run_installer(
            state_flags=("groupadd-fails", "flaky-configure"))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((state / "configured").exists())
        self.assertIn("nova:x:101:",
                      (etc / "group").read_text(encoding="utf-8"))

    def test_broken_install_repaired_when_groupadd_always_fails(self):
        # Device log 2026-12-26: existing broken install (novnc already
        # unpacked, no nova group), all lock files deleted by hand,
        # dpkg --configure -a immediately recreates the groupadd lock
        # failure. Repair must create nova by direct /etc/group append
        # before configuring, since groupadd itself never succeeds.
        result, state, etc = self.run_installer(
            state_flags=("unpacked", "groupadd-always-fails"))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("nova:x:101:",
                      (etc / "group").read_text(encoding="utf-8"))
        # Postinst also creates the nova user; with useradd locks broken
        # the same way, repair must append passwd/shadow entries too.
        self.assertIn("nova:x:100:101::/var/lib/nova:/bin/bash",
                      (etc / "passwd").read_text(encoding="utf-8"))
        self.assertIn("nova:*:", (etc / "shadow").read_text(encoding="utf-8"))
        self.assertIn("nova:*::",
                      (etc / "gshadow").read_text(encoding="utf-8"))
        self.assertTrue((state / "configured").exists())
        self.assertIn("direct", result.stdout)

    def test_persistently_unconfigured_package_fails_loudly(self):
        # Negative case: configure never succeeds, apt always claims
        # success. The installer must exit nonzero, not report installed.
        result, state, _ = self.run_installer(
            state_flags=("groupadd-fails", "configure-always-fails"))
        self.assertFalse((state / "configured").exists())
        self.assertNotEqual(result.returncode, 0,
                            result.stdout + result.stderr)
        self.assertNotIn("desktop packages installed", result.stdout)

    def test_concurrent_installers_are_serialized(self):
        if shutil.which("flock") is None:
            self.skipTest("flock not available")
        (procs, outputs), state, _ = self.run_installer(
            packages="xfce4", concurrent=True)
        self.assertEqual([proc.returncode for proc in procs], [0, 0],
                         outputs)
        lines = (state / "order").read_text(encoding="utf-8").splitlines()
        self.assertGreaterEqual(len(lines), 4, lines)
        self.assertEqual(len(lines) % 2, 0, lines)
        # Each start is immediately followed by its own end: the two
        # installers never overlap inside apt.
        for start, end in zip(lines[::2], lines[1::2]):
            self.assertTrue(start.startswith("start "), lines)
            self.assertEqual(start.split()[1], end.split()[1], lines)
            self.assertTrue(end.startswith("end "), lines)


if __name__ == "__main__":
    unittest.main()
