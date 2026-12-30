"""Checks for the Android v2 container assets.

The Android app cannot be built in this environment, so these tests guard the
data and scripts that drive its installer and provisioning flow.
"""

import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ASSETS = REPO / "projects" / "android" / "app" / "src" / "main" / "assets" / "container"
CATALOG = ASSETS / "catalog.json"
JAVA = (REPO / "projects" / "android" / "app" / "src" / "main" / "java"
        / "dev" / "g4f" / "android" / "container")
CPP = REPO / "projects" / "android" / "app" / "src" / "main" / "cpp"
ANDROID_PROJECT = REPO / "projects" / "android"
WORKFLOW = REPO / ".github" / "workflows" / "build-packages.yml"
ABIS = ("arm64-v8a", "x86_64")
SHA256 = re.compile(r"^[0-9a-f]{64}$")
COMMIT = re.compile(r"^[0-9a-f]{40}$")


class AndroidContainerCatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = json.loads(CATALOG.read_text(encoding="utf-8"))

    def assert_asset(self, asset, label):
        self.assertTrue(asset["url"].startswith(("https://", "http://")), label)
        self.assertRegex(asset["sha256"], SHA256, label)
        self.assertGreater(asset.get("bytes", 0), 0, label)

    def test_schema_and_distribution(self):
        self.assertEqual(self.catalog["schema"], 1)
        self.assertEqual(self.catalog["distribution"]["id"], "debian-trixie")
        self.assertEqual(self.catalog["distribution"]["name"], "Debian 13 (trixie)")
        python = self.catalog["runtime"]["python"]
        self.assertTrue(python["version"].startswith("3.13."))
        self.assertIn("trixie", python["source"])
        for packages in python["packages"].values():
            for package in packages:
                self.assertNotIn("bookworm", package["url"])
                self.assertNotIn("deb12", package["url"])

    def test_rootfs_assets_are_pinned(self):
        rootfs = self.catalog["distribution"]["rootfs"]
        self.assertEqual(set(rootfs), set(ABIS))
        # These pins come from the actual blobs; a stale byte count made
        # prepare_prebuilt.py fail even though the SHA-256 was correct.
        self.assertEqual(rootfs["arm64-v8a"]["bytes"], 49868065)
        self.assertEqual(rootfs["x86_64"]["bytes"], 49503992)
        for abi, asset in rootfs.items():
            with self.subTest(abi=abi):
                self.assert_asset(asset, abi)
                commit = asset["url"].split("/")[5]
                self.assertRegex(commit, COMMIT)
                self.assertTrue(asset["url"].endswith("/rootfs.tar.gz"))

    def test_runtime_assets(self):
        runtime = self.catalog["runtime"]
        for name in ("proot", "libtalloc", "libandroid-shmem"):
            packages = runtime[name]["packages"]
            self.assertEqual(set(packages), set(ABIS))
            for abi, asset in packages.items():
                with self.subTest(name=name, abi=abi):
                    self.assert_asset(asset, f"{name}/{abi}")
                    self.assertTrue(asset["url"].endswith(".deb"))
                    self.assertTrue(runtime[name]["license"])

    def test_static_curl_is_pinned_for_sandbox_cli(self):
        curl = self.catalog["runtime"]["curl"]
        self.assertRegex(curl["version"], r"^\d+\.\d+\.\d+$")
        self.assertEqual(set(curl["packages"]), set(ABIS))
        for abi, asset in curl["packages"].items():
            with self.subTest(abi=abi):
                self.assert_asset(asset, f"curl/{abi}")
                self.assertTrue(asset["url"].endswith(".tar.xz"))
                self.assertRegex(asset["binary_sha256"], SHA256, abi)

        script = (ANDROID_PROJECT / "prepare_curl.py").read_text(encoding="utf-8")
        for needle in ('r:xz', 'getmember("curl")', 'binary_sha256',
                       'write_executable(output / "curl", binary)'):
            with self.subTest(needle=needle):
                self.assertIn(needle, script)

        gradle = (ANDROID_PROJECT / "app" / "build.gradle").read_text(encoding="utf-8")
        for needle in ('prepareCurlBinary', 'prepare_curl.py',
                       'dependsOn preparePrebuiltOverlay',
                       'build/curl-bin/${containerPythonAbi}/curl',
                       'rename { "curl" }'):
            with self.subTest(needle=needle):
                self.assertIn(needle, gradle)

    def test_prepare_download_retries_transient_failures(self):
        # A single HTTP 429 from the static-curl release host failed the
        # Android desktop install workflow; the shared download() helper
        # behind prepare_curl/proot/novnc/prebuilt must retry transient
        # failures instead of aborting the build, but not client errors
        # like the 404 prepare_proot falls back on.
        import sys
        import urllib.error
        from unittest import mock

        sys.path.insert(0, str(ANDROID_PROJECT))
        try:
            import prepare_proot
        finally:
            sys.path.remove(str(ANDROID_PROJECT))

        def http_error(code, headers=None):
            return urllib.error.HTTPError(
                "https://example.invalid/asset", code, "error", headers, None)

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self):
                return b"payload"

        with mock.patch.object(prepare_proot.time, "sleep") as sleep:
            flaky = mock.Mock(side_effect=[http_error(429), http_error(503), Response()])
            with mock.patch.object(prepare_proot.urllib.request, "urlopen", flaky):
                self.assertEqual(prepare_proot.fetch("https://example.invalid/asset"),
                                 b"payload")
            self.assertEqual(flaky.call_count, 3)

            gone = mock.Mock(side_effect=http_error(404))
            with mock.patch.object(prepare_proot.urllib.request, "urlopen", gone):
                with self.assertRaises(urllib.error.HTTPError):
                    prepare_proot.fetch("https://example.invalid/asset")
            self.assertEqual(gone.call_count, 1)

            limited = mock.Mock(side_effect=http_error(429, {"Retry-After": "7"}))
            with mock.patch.object(prepare_proot.urllib.request, "urlopen", limited):
                with self.assertRaises(urllib.error.HTTPError):
                    prepare_proot.fetch("https://example.invalid/asset")
            self.assertEqual(limited.call_count, prepare_proot.DOWNLOAD_ATTEMPTS)
            self.assertIn(mock.call(7.0), sleep.call_args_list)

    def test_ca_bundle_is_shipped_before_any_https_request(self):
        bundle = ASSETS / "scripts" / "ca-certificates.crt"
        self.assertTrue(bundle.is_file())
        content = bundle.read_text(encoding="utf-8", errors="replace")
        self.assertGreater(content.count("BEGIN CERTIFICATE"), 20)

        script = (ANDROID_PROJECT / "prepare_ca_bundle.py").read_text(encoding="utf-8")
        for needle in ("certifi", "ca-certificates.crt", "BEGIN CERTIFICATE"):
            with self.subTest(needle=needle):
                self.assertIn(needle, script)

        gradle = (ANDROID_PROJECT / "app" / "build.gradle").read_text(encoding="utf-8")
        self.assertIn("prepareCaBundle", gradle)
        self.assertIn("prepare_ca_bundle.py", gradle)

        manager = (JAVA / "ContainerManager.java").read_text(encoding="utf-8")
        for needle in ('copyAssetFile("container/scripts/ca-certificates.crt"',
                       'new File(rootfs, "etc/ssl/certs/ca-certificates.crt")',
                       "target.delete()"):
            with self.subTest(needle=needle):
                self.assertIn(needle, manager)

    def test_ports_are_distinct(self):
        g4f = self.catalog["g4f"]
        ports = [g4f["api_port"], g4f["vnc_port"], g4f["novnc_port"]]
        self.assertEqual(len(ports), len(set(ports)))
        self.assertGreater(min(ports), 1024)
        self.assertLess(max(ports), 65536)
        launcher = (ASSETS / "scripts" / "start-api.sh").read_text(encoding="utf-8")
        self.assertIn("export G4F_VNC_PORT=" + str(g4f["vnc_port"]), launcher)

    def test_package_lists(self):
        g4f = self.catalog["g4f"]
        # g4f-go supplies CPython and pip. Debian Python/venv packages are dead
        # weight; the interactive container gets git/sudo/procps/nano instead.
        for package in ("ca-certificates", "sudo", "git", "procps", "nano"):
            self.assertIn(package, g4f["base_packages"])
        for package in ("python3", "python3-pip", "python3-venv", "curl"):
            self.assertNotIn(package, g4f["base_packages"])
        self.assertEqual(g4f["base_packages"], g4f["prebuilt_build"]["packages"])
        for package in ("xfce4", "tigervnc-standalone-server", "novnc",
                        "dbus-x11", "procps"):
            self.assertIn(package, g4f["desktop_packages"])

    def test_prebuilt_overlay_is_pinned_to_release_for_apk_installs(self):
        g4f = self.catalog["g4f"]
        build = g4f["prebuilt_build"]
        self.assertEqual(build["version"], "v4")
        # app/build.gradle copies the overlay into assets/container/prebuilt-tgz.
        self.assertTrue(build["url"].startswith("asset:container/prebuilt-tgz/"))
        self.assertTrue(build["url"].endswith(".tgz"))
        self.assertNotIn("/g4f-venv", " ".join(build["packages"]))
        self.assertNotIn("python3", " ".join(build["packages"]))
        self.assertIn("flask", build["pip"])

        # The APK bundles the pinned overlay (see copyPrebuilt in
        # app/build.gradle); ContainerManager reads "asset:" URLs from the APK.
        prebuilt = g4f.get("prebuilt")
        self.assertIsNotNone(prebuilt)
        self.assertEqual(prebuilt["url"], build["url"])
        self.assertEqual(prebuilt["version"], build["version"])
        self.assertRegex(prebuilt["sha256"], SHA256)
        self.assertGreater(prebuilt.get("bytes", 0), 0)
        # prepare_prebuilt.py pin_catalog() records the ABI the overlay was built for.
        self.assertIn(g4f.get("prebuilt_abi"), ("arm64-v8a", "x86_64"))

        script = (ANDROID_PROJECT / "prepare_prebuilt.py").read_text(encoding="utf-8")
        for needle in ('"prebuilt_build"', "docker", "buildx", "FROM scratch AS base",
                       "g4f-go install -e", "g4f-bin/g4f-go",
                       "rootfs.tar.gz", "ca-certificates.crt", "write_archive",
                       "pin_catalog", '"prebuilt_abi"'):
            with self.subTest(needle=needle):
                self.assertIn(needle, script)
        self.assertNotIn("/opt/g4f-venv/bin/python", script)
        self.assertNotIn("python3 -m venv", script)

        gradle = (ANDROID_PROJECT / "app" / "build.gradle").read_text(encoding="utf-8")
        for needle in ("preparePrebuiltOverlay", "prepare_prebuilt.py",
                       "copyPrebuiltAssets", "container/prebuilt",
                       "prepareCaBundle"):
            with self.subTest(needle=needle):
                self.assertIn(needle, gradle)
        pre_build = re.search(r"preBuild\.dependsOn(.*?)\n\ndependencies", gradle, re.S)
        self.assertIsNotNone(pre_build)
        for needle in ("copyPrebuiltAssets", "preparePrebuiltOverlay"):
            with self.subTest(needle=needle):
                self.assertNotIn(needle, pre_build.group(1))

        manager = (JAVA / "ContainerManager.java").read_text(encoding="utf-8")
        self.assertIn('asset.url.startsWith("asset:")', manager)
        self.assertIn('context.getAssets().open(path)', manager)

        catalog_java = (JAVA / "ContainerCatalog.java").read_text(encoding="utf-8")
        self.assertIn('prebuilt_abi', catalog_java)
        self.assertIn('abiSupported(prebuiltAbi)', catalog_java)

    def test_desktop_prebuilt_overlay_is_pinned_when_present(self):
        desktop = self.catalog["g4f"].get("desktop_prebuilt")
        if desktop is None:
            self.skipTest("no desktop overlay pinned yet")
        self.assert_asset(desktop, "desktop_prebuilt")
        self.assertIn("/releases/download/", desktop["url"])
        self.assertNotIn("/latest/download/", desktop["url"])
        self.assertIn("trixie", desktop["url"])
        self.assertNotIn("bookworm", desktop["url"])
        # Single-ABI asset: the pin must record its ABI so a mismatched
        # device falls back to apt instead of extracting wrong-arch XFCE.
        self.assertIn(self.catalog["g4f"].get("desktop_prebuilt_abi"),
                      ("arm64-v8a", "x86_64"))

    def test_desktop_overlay_builder_and_abi_guard(self):
        script = (ANDROID_PROJECT / "prepare_desktop_prebuilt.py").read_text(
            encoding="utf-8")
        for needle in ('"desktop_packages"', '"base_packages"',
                       "g4f-trixie-desktop", "stage_overlay",
                       '"desktop_prebuilt_abi"', "getent passwd nova",
                       "/usr/bin/Xvnc", "VERSION_ID"):
            with self.subTest(needle=needle):
                self.assertIn(needle, script)
        self.assertIn('DESKTOP_FILENAME = "g4f-trixie-desktop-v1.tar.gz"',
                      script)
        catalog_java = (JAVA / "ContainerCatalog.java").read_text(
            encoding="utf-8")
        self.assertIn("desktop_prebuilt_abi", catalog_java)
        self.assertIn("abiSupported(desktopPrebuiltAbi)", catalog_java)

    def test_release_builds_and_publishes_the_desktop_overlay(self):
        workflow = WORKFLOW.read_text(encoding="utf-8")
        prebundle = workflow[workflow.index("  build-android-prebundle:"):
                             workflow.index("  build-android:")]
        # Same run as the base overlay: it replaces the dpkg database.
        for needle in ('--desktop-url "$RELEASE_URL/$DESKTOP_FILE"',
                       'name: android-desktop-prebundle'):
            self.assertIn(needle, prebundle)
        release = workflow[workflow.index("  create-release:"):]
        self.assertIn("name: android-desktop-prebundle", release)
        self.assertIn("cp -v ./release/android-desktop/*.tgz ./release/flat/\n", release)
        # One switch for building, uploading and publishing it.
        self.assertRegex(workflow, r'\n  DESKTOP_PREBUNDLE: "(true|false)"\n')
        self.assertEqual(workflow.count("env.DESKTOP_PREBUNDLE == 'true'"), 2)
        self.assertEqual(workflow.count('"$DESKTOP_PREBUNDLE" = true ]'), 2)

    @unittest.skipUnless(shutil.which("javac") and shutil.which("java"), "needs a JDK")
    def test_symlinks_to_parent_folders_are_extracted(self):
        """They were all skipped, on x86_64 with them the dynamic loader."""
        manager = (JAVA / "ContainerManager.java").read_text(encoding="utf-8")
        start = manager.index("    private static List<String> pathSegments(")
        functions = manager[start:manager.index("    private static void chmod(", start)]
        cases = {
            ("usr/lib64/ld.so", "../lib/x/ld.so"): "../lib/x/ld.so",
            ("etc/os-release", "../usr/lib/os-release"): "../usr/lib/os-release",
            ("bin", "usr/bin"): "usr/bin",
            ("usr/bin/more", "/bin/more"): "../../bin/more",
            ("a/b", "../../etc/passwd"): "null",
        }
        calls = "".join(f'System.out.println(relativeLink("{name}", "{link}"));'
                        for name, link in cases)
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "Links.java"
            source.write_text("import java.util.*;\nclass Links {\n" + functions
                              + "public static void main(String[] a) {" + calls + "}}\n",
                              encoding="utf-8")
            subprocess.run(["javac", str(source)], check=True, capture_output=True)
            output = subprocess.run(["java", "-cp", folder, "Links"], check=True,
                                    capture_output=True, text=True).stdout
        self.assertEqual(output.split("\n")[:-1], list(cases.values()))

    def test_app_falls_back_to_apt_without_the_desktop_overlay(self):
        manager = (JAVA / "ContainerManager.java").read_text(encoding="utf-8")
        download = manager.index("download(catalog.desktopPrebuilt, desktopArchive")
        self.assertIn("desktopPrebuilt = false;", manager[download:download + 700])
        catalog = (JAVA / "ContainerCatalog.java").read_text(encoding="utf-8")
        # Fits only the bundled overlay, and its URL changes every release:
        # that must not invalidate containers.
        self.assertIn("(prebuilt == null || g4f.isNull(\"desktop_prebuilt\"))", catalog)
        self.assertRegex(catalog, r"libandroidShmem,\s+prebuilt, null\);")

    def test_pinning_replaces_a_desktop_overlay_of_another_build(self):
        import sys
        sys.path.insert(0, str(ANDROID_PROJECT))
        try:
            import prepare_prebuilt
        finally:
            sys.path.remove(str(ANDROID_PROJECT))
        config = self.catalog["g4f"]["prebuilt_build"]
        asset = {"sha256": "0" * 64, "bytes": 1}
        desktop = {"url": "https://example.invalid/d.tgz", "sha256": "1" * 64, "bytes": 2}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "catalog.json"
            path.write_text(json.dumps(self.catalog), encoding="utf-8")
            for value in (desktop, None):
                prepare_prebuilt.pin_catalog(path, config, asset, "arm64-v8a", value)
                pinned = json.loads(path.read_text(encoding="utf-8"))["g4f"]
                self.assertEqual(pinned["desktop_prebuilt"], value)
                self.assertEqual(pinned["prebuilt"]["sha256"], asset["sha256"])

    def test_chat_accepts_shared_files(self):
        manifest = (ANDROID_PROJECT / "app/src/main/AndroidManifest.xml").read_text(encoding="utf-8")
        chat = manifest[manifest.index('android:name=".MainActivity"'):]
        chat = chat[:chat.index("</activity>")]
        self.assertRegex(chat, r'(?s)action\.SEND"[^<]*/>\s*<action[^>]*SEND_MULTIPLE"'
                               r'.*?mimeType="\*/\*"')
        shared = (JAVA.parent / "SharedFiles.java").read_text(encoding="utf-8")
        # Other apps must not make us upload our own private files, and the
        # page's change handler would import settings from a shared .json.
        self.assertIn("SCHEME_CONTENT.equals(uri.getScheme())", shared)
        self.assertIn('authority.startsWith(context.getPackageName() + ".")', shared)
        self.assertIn("imports(files[0])", shared)

    def test_container_only_gets_the_download_folder(self):
        manager = (JAVA / "ContainerManager.java").read_text(encoding="utf-8")
        self.assertNotIn('argv.add("/sdcard")', manager)
        self.assertIn("if (!DownloadsAccess.granted(context)", manager)
        access = (JAVA / "DownloadsAccess.java").read_text(encoding="utf-8")
        self.assertIn('CONTAINER_PATH = "/sdcard/Download"', access)
        manifest = (ANDROID_PROJECT / "app/src/main/AndroidManifest.xml").read_text(encoding="utf-8")
        self.assertIn("android.permission.MANAGE_EXTERNAL_STORAGE", manifest)

    def test_novnc_release_is_pinned_and_branded_at_build_time(self):
        novnc = self.catalog["runtime"]["novnc"]
        self.assertRegex(novnc["version"], r"^\d+\.\d+\.\d+$")
        self.assert_asset(novnc, "novnc")
        self.assertTrue(novnc["url"].endswith(f"/v{novnc['version']}.tar.gz"))

        generator = (ANDROID_PROJECT / "prepare_novnc.py").read_text(encoding="utf-8")
        for needle in ("catalog[\"runtime\"][\"novnc\"]", "asset[\"bytes\"]",
                       "novnc-brand.sh", "novnc-index.html", "g4f-controls.js",
                       "g4f.svg", "UI_FILES"):
            with self.subTest(needle=needle):
                self.assertIn(needle, generator)

        gradle = (ANDROID_PROJECT / "app" / "build.gradle").read_text(encoding="utf-8")
        for needle in ("prepareNovncClient", "prepare_novnc.py", "copyNovncAssets",
                       'outputs.dir("${rootDir}/build/novnc-client")',
                       'from("${rootDir}/build/novnc-client")',
                       'into("src/main/assets/container/scripts/novnc")'):
            with self.subTest(needle=needle):
                self.assertIn(needle, gradle)

        provision = (ASSETS / "scripts" / "provision-desktop.sh").read_text(
            encoding="utf-8")
        self.assertIn("G4F_DESKTOP_NOVNC_ASSETS=/g4f-scripts/novnc", provision)

        installer = (REPO / "bin" / "install-desktop.sh").read_text(encoding="utf-8")
        self.assertIn('[ -f "$NOVNC_ASSETS/vnc.html" ]', installer)
        self.assertIn("rm -rf /usr/share/novnc", installer)

        index = (REPO / "docker" / "novnc-index.html").read_text(encoding="utf-8")
        self.assertIn('href="g4f.svg"', index)

    def test_provisioning_scripts(self):
        scripts = ASSETS / "scripts"
        expected = {
            "provision-base.sh": ["/g4f-src", "/g4f-bin/g4f-go api",
                                  "/g4f-scripts/ca-certificates.crt",
                                  "export G4F_VNC_PORT=5901",
                                  "export G4F_NOVNC_DIR=/usr/share/novnc",
                                  "dpkg --configure -a", "apt-get -f install -y",
                                  "write_resolv", "clear_apt_locks",
                                  "--bind 127.0.0.1:1337 --debug --no-reload",
                                  "unset PYTHONHOME G4F_PYTHON VIRTUAL_ENV PYTHONPATH",
                                  "for attempt in 1 2 3",
                                  "apt-get update -qq", "exit 1",
                                  "installing CA certificate bundle",
                                  "apt-get install -y --no-install-recommends ca-certificates",
                                  "update-ca-certificates",
                                  "SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt",
                                  "NODE_EXTRA_CA_CERTS=/etc/ssl/certs/ca-certificates.crt",
                                  "sudo git procps nano"],
            "provision-desktop.sh": ["xfce4", "dbus-x11", "procps",
                                     "cp /g4f-scripts/g4f-desktop",
                                     'G4F_DESKTOP_REPAIR="${G4F_DESKTOP_REPAIR:-1}"',
                                     "G4F_DESKTOP_NOVNC_ASSETS=/g4f-scripts/novnc",
                                     "/g4f-bin/install-desktop.sh"],
            "g4f-desktop": ["Xvnc :1", "dbus-run-session -- startxfce4",
                            "XDG_RUNTIME_DIR=/tmp/g4f-desktop-runtime",
                            "while kill -0 \"$vnc_pid\"",
                            "Xvnc :1 did not start"],
            "start-api.sh": ["/g4f-bin/g4f-go api",
                             "export G4F_VNC_PORT=5901",
                             "export G4F_NOVNC_DIR=/usr/share/novnc",
                             "unset PYTHONHOME G4F_PYTHON VIRTUAL_ENV PYTHONPATH"],
            "start-desktop.sh": ["g4f-desktop",
                                 "unset PYTHONHOME G4F_PYTHON VIRTUAL_ENV PYTHONPATH"],
        }
        for name, needles in expected.items():
            with self.subTest(script=name):
                path = scripts / name
                self.assertTrue(path.exists())
                content = path.read_text(encoding="utf-8")
                self.assertTrue(content.startswith("#!/bin/sh"))
                for needle in needles:
                    self.assertIn(needle, content)
        base = (scripts / "provision-base.sh").read_text(encoding="utf-8")
        ca_step = base.index("installing CA certificate bundle")
        python_step = base.index("installing base packages")
        self.assertLess(ca_step, python_step)
        self.assertNotIn("python3 python3-pip python3-venv", base)
        self.assertNotIn("/opt/g4f-venv", base)
        self.assertNotIn("python3 -m venv", base)
        # noVNC is served by the API at /desktop/, so the desktop launcher must
        # not start a second websockify HTTP server.
        self.assertNotIn("websockify",
                         (scripts / "provision-desktop.sh").read_text(encoding="utf-8"))


    def test_sandbox_cli_menu_in_desktop(self):
        # Gradle ships the sandbox menu entries/directories/icons as assets;
        # sandbox-cli itself already rides in /g4f-bin (all of bin/).
        gradle = (ANDROID_PROJECT / "app" / "build.gradle").read_text(encoding="utf-8")
        for needle in ("copySandboxMenuAssets", "docker/sandbox-menu",
                       "g4f-sandbox-*.desktop", "desktop-directories",
                       "g4f-sandbox-cli.svg", "g4f-sandbox-applications.svg",
                       'into("src/main/assets/container/scripts/sandbox-menu")'):
            with self.subTest(needle=needle):
                self.assertIn(needle, gradle)
        self.assertTrue((REPO / "bin" / "sandbox-cli").exists())
        self.assertGreater(
            len(list((REPO / "docker" / "sandbox-menu").glob("g4f-sandbox-*.desktop"))), 50)

        installer = (ASSETS / "scripts" / "install-sandbox-menu.sh").read_text(
            encoding="utf-8")
        self.assertTrue(installer.startswith("#!/bin/sh"))
        for needle in ("/g4f-scripts/sandbox-menu", "/usr/share/applications",
                       "/usr/share/desktop-directories",
                       "g4f-sandbox-cli.svg", "/g4f-bin/sandbox-*",
                       "patch-xfce-menu.py"):
            with self.subTest(needle=needle):
                self.assertIn(needle, installer)

        # Installed at provisioning and, for older desktops, on desktop start.
        provision = (ASSETS / "scripts" / "provision-desktop.sh").read_text(
            encoding="utf-8")
        self.assertIn("sh /g4f-scripts/install-sandbox-menu.sh", provision)
        launcher = (ASSETS / "scripts" / "g4f-desktop").read_text(encoding="utf-8")
        self.assertIn("install-sandbox-menu.sh", launcher)

    def test_native_pty_bindings(self):
        java = (JAVA / "TerminalSession.java").read_text(encoding="utf-8")
        cpp = (CPP / "pty.cpp").read_text(encoding="utf-8")
        methods = set(re.findall(r"native\s+\w+\s+(native\w+)\(", java))
        self.assertTrue(methods)
        for method in methods:
            with self.subTest(method=method):
                self.assertIn(
                    f"Java_dev_g4f_android_container_TerminalSession_{method}", cpp)
        self.assertIn('System.loadLibrary("g4f_pty")', java)
        self.assertIn("add_library(g4f_pty SHARED pty.cpp)",
                      (CPP / "CMakeLists.txt").read_text(encoding="utf-8"))

    def test_linkfix_preload(self):
        manager = (JAVA / "ContainerManager.java").read_text(encoding="utf-8")
        for needle in ('nativeLibraryDir.getAbsolutePath() + ":/g4f-native"',
                       '"export LD_PRELOAD=/g4f-native/libg4f_linkfix.so; "'):
            with self.subTest(needle=needle):
                self.assertIn(needle, manager)

        cmake = (CPP / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn('set(CMAKE_CXX_STANDARD_LIBRARIES "")', cmake)
        self.assertIn("add_library(g4f_linkfix SHARED linkfix.cpp)", cmake)
        self.assertIn("-nostdlib", cmake)
        self.assertIn("-Wl,--unresolved-symbols=ignore-all", cmake)

        shim = (CPP / "linkfix.cpp").read_text(encoding="utf-8")
        self.assertIn('extern "C" int link(const char* oldpath, const char* newpath)', shim)
        self.assertIn('open(newpath, O_WRONLY_VALUE | O_CREAT_VALUE | O_TRUNC_VALUE', shim)

    def test_terminal_bridge(self):
        view = (JAVA / "TerminalView.java").read_text(encoding="utf-8")
        for method in ("public interface Listener", "void onInput(int sessionId, byte[] data)",
                       "public synchronized void write(byte[] data)",
                       "public void sendText(String text)", "public void sendKey(String name)",
                       "public String getSelectedText()", "public void selectAll()",
                       "public boolean copySelection()", "public void toggleSelectionMode()",
                       "public void showBanner()", "public void showProcessExit("):
            with self.subTest(method=method):
                self.assertIn(method, view)
        activity = (JAVA / "ContainerActivity.java").read_text(encoding="utf-8")
        for needle in ("new TerminalView(this)", "terminalListener",
                       "service.writeBytes(sessionId, data)",
                       "service.resize(sessionId, cols, rows)",
                       "service.close(activeTerminal.sessionId())",
                       "service.closeAllSessions()"):
            with self.subTest(needle=needle):
                self.assertIn(needle, activity)
        self.assertNotIn("AndroidTerminal", activity)
        self.assertNotIn("file:///android_asset/container/terminal.html", activity)
        self.assertNotIn("addJavascriptInterface(new TerminalBridge", activity)
        service = (JAVA / "ContainerService.java").read_text(encoding="utf-8")
        self.assertIn("public void writeBytes(int sessionId, byte[] data)", service)

    def test_install_confirm_and_busy_guard(self):
        # A second Install tap during provisioning used to reset the rootfs
        # (and restart the 60 MB runtime download), which looked like a hang.
        service = (JAVA / "ContainerService.java").read_text(encoding="utf-8")
        activity = (JAVA / "ContainerActivity.java").read_text(encoding="utf-8")
        self.assertIn("// Refresh after every setup/desktop-setup exit.", service)
        for needle in ("public boolean isBusy()", "public boolean isReady()",
                       "installing || isProvisioningRunning()"):
            with self.subTest(needle=needle):
                self.assertIn(needle, service)
        for needle in ("private void confirmInstall(final boolean withDesktop)",
                       "if (service.isBusy())", "if (service.hasContainer())",
                       "Reinstall container?",
                       "confirmInstall(desktopCheckBox.isChecked())"):
            with self.subTest(needle=needle):
                self.assertIn(needle, activity)

    def test_update_keeps_existing_container(self):
        # An app update that bumped catalog assets used to report the
        # container as outdated and ask for Install, which deleted all of the
        # user's files and tools. The container now stays installed; only the
        # app's own files next to the rootfs are refreshed.
        catalog = (JAVA / "ContainerCatalog.java").read_text(encoding="utf-8")
        manager = (JAVA / "ContainerManager.java").read_text(encoding="utf-8")
        service = (JAVA / "ContainerService.java").read_text(encoding="utf-8")
        self.assertIn("public final String fingerprint;", catalog)
        self.assertIn("fingerprint(rootfs, proot, libtalloc, libandroidShmem,",
                      catalog)
        problem = manager.split("public String installProblem() {", 1)[1]
        problem = problem.split("\n    }\n", 1)[0]
        self.assertNotIn("ingerprint", problem)
        self.assertNotIn("outdated after app update", manager)

        update = manager.split("public void updateAppFiles(", 1)[1]
        update = update.split("private static void moveTree(", 1)[0]
        for needle in ('copyAssetTree("container/scripts", scripts);',
                       'copyAssetTree("container/bin", binDir);',
                       "downloadOnce(catalog.libtalloc, tallocDeb, listener);",
                       "moveTree(fresh, runtime);"):
            with self.subTest(needle=needle):
                self.assertIn(needle, update)
        for forbidden in ("reset()", "deleteRecursively(rootfs)",
                          "deleteRecursively(scripts)",
                          "deleteRecursively(runtime)", "extractTarGz("):
            with self.subTest(forbidden=forbidden):
                self.assertNotIn(forbidden, update)
        # The library stamp decides whether an update must replace them.
        self.assertIn("runtimeFingerprint = fingerprint(libtalloc, libandroidShmem);",
                      catalog)
        self.assertIn("manager.updateAppFiles(this::notifyProgress);", service)
        self.assertIn("if (updatingAppFiles) return true;", service)
        # Before the activity connects: it opens a shell right away.
        created = service.split("public void onCreate() {", 1)[1]
        self.assertIn("updateAppFilesIfNeeded();", created.split("@Override", 1)[0])
        self.assertIn('writeFile(installedMarker, catalog.fingerprint + "\\n");',
                      manager)
        for needle in ("deleteRecursively(downloads);",
                       "deleteRecursively(scripts);",
                       "deleteRecursively(binDir);",
                       "deleteRecursively(temp);",
                       "Os.lstat(file.getAbsolutePath())"):
            with self.subTest(needle=needle):
                self.assertIn(needle, manager)

    def test_install_recognized_after_reinstall(self):
        # Reinstall reported "ready" while isInstalled() was false (lost
        # bin/sh symlink or missing PRoot libs), so every start looped on
        # "install the container first". Install now repairs the shell
        # link, verifies itself, and errors name the missing piece.
        manager = (JAVA / "ContainerManager.java").read_text(encoding="utf-8")
        service = (JAVA / "ContainerService.java").read_text(encoding="utf-8")
        activity = (JAVA / "ContainerActivity.java").read_text(encoding="utf-8")
        for needle in ("public String installProblem()",
                       "private void repairShellLink()",
                       "repairShellLink();",
                       '"Install incomplete: " + problem',
                       "PRoot native libraries missing from the APK"):
            with self.subTest(needle=needle):
                self.assertIn(needle, manager)
        # java.nio.file.Files is API 26+; minSdk 24 must not touch it.
        self.assertNotIn("Files.readAllBytes", manager)
        self.assertNotIn("Files.isSymbolicLink", manager)
        self.assertIn("notInstalledMessage()", service)
        self.assertNotIn("Install the container first", service + activity)

    def test_provisioning_output_is_logged(self):
        # A download that stalls on a phone must leave evidence behind, and a
        # failed script must keep its own exit status (pipefail, not tee's).
        service = (JAVA / "ContainerService.java").read_text(encoding="utf-8")
        self.assertIn("private static String loggedScript(String script)", service)
        self.assertIn("bash -o pipefail -c", service)
        self.assertIn('+ " 2>&1 | tee -a " + log', service)
        self.assertIn('loggedScript("provision-base.sh")', service)
        self.assertIn('loggedScript("provision-desktop.sh")', service)
        self.assertIn("provision-base.log", service)

    def test_container_webview_cdp_bridge(self):
        # Provider automation in the container attaches to the app's WebView
        # DevTools socket instead of trying to launch Chrome.
        manager = (JAVA / "ContainerManager.java").read_text(encoding="utf-8")
        activity = (JAVA / "ContainerActivity.java").read_text(encoding="utf-8")
        cdp = (REPO / "g4f" / "requests" / "cdp.py").read_text(encoding="utf-8")
        self.assertIn("G4F_WEBVIEW_DEVTOOLS_SOCKET=webview_devtools_remote_", manager)
        self.assertIn("android.os.Process.myPid()", manager)
        # The API launcher and the shell profile must carry the hand-off even
        # when a session was started without prootEnv(), and the scripts dir
        # gets a socket file for sessions that lose the environment entirely.
        self.assertIn('"export G4F_CONTAINER=1\\n" +', manager)
        self.assertIn(
            '"export G4F_WEBVIEW_DEVTOOLS_SOCKET=webview_devtools_remote_"',
            manager,
        )
        self.assertIn('new File(scripts, "webview-devtools-socket")', manager)
        for needle in ("G4FAutomation",
                       "setWebContentsDebuggingEnabled(isWebViewDebugEnabled())",
                       'loadDataWithBaseURL("http://127.0.0.1:1337/"',
                       "createAutomationWebView", "destroyAutomationWebView",
                       "addJavascriptInterface(new AutomationBridge()"):
            with self.subTest(needle=needle):
                self.assertIn(needle, activity)
        for needle in ("G4F_WEBVIEW_DEVTOOLS_SOCKET", "G4F_WEBVIEW_PID",
                       "G4F_CONTAINER"):
            with self.subTest(needle=needle):
                self.assertIn(needle, cdp)

    def test_container_ui_tabs_and_lifecycle(self):
        activity = (JAVA / "ContainerActivity.java").read_text(encoding="utf-8")
        service = (JAVA / "ContainerService.java").read_text(encoding="utf-8")
        manager = (JAVA / "ContainerManager.java").read_text(encoding="utf-8")
        view = (JAVA / "TerminalView.java").read_text(encoding="utf-8")

        # Home, Chat, API and Desktop are pinned before the scrollable shell
        # tabs, so adding a shell can never hide the navigation buttons.
        order = ['addFixedButton("home"', 'addFixedButton("chat"',
                 'addFixedButton("api"', 'addFixedButton("desktop"']
        positions = [activity.index(needle) for needle in order]
        self.assertEqual(positions, sorted(positions))
        fixed_end = activity.index('tabBar.addView(tabButton("+ Shell"')
        self.assertLess(positions[-1], fixed_end)
        self.assertIn("tabBar.addView(tabButton(\"+ Shell\"", activity)
        self.assertIn("tabBar.addView(tabButton(\"Close\"", activity)
        self.assertIn("tabBar.addView(tabButton(\"Close All\"", activity)
        self.assertIn("tabScroller = new HorizontalScrollView(this);", activity)
        self.assertIn("tabScroller.setHorizontalScrollBarEnabled(false);", activity)
        self.assertIn("scrollActiveTabIntoView()", activity)
        self.assertIn("tabScroller.smoothScrollTo(", activity)
        self.assertIn("styleTabs()", activity)

        # The top button group keeps only Install, Classic and Stop; Chat lives
        # in the pinned tab bar and opens the API's bundled GUI.
        self.assertNotIn('button("Shell"', activity)
        self.assertNotIn('button("API"', activity)
        self.assertNotIn('button("VNC"', activity)
        self.assertNotIn('button("Chat"', activity)
        # Home/Chat/Desktop all go through openLocal(), which serves them
        # from the shared https://g4f.local origin (LocalOrigin tunnels to
        # the container API) and falls back to http://127.0.0.1:1337 on
        # WebViews without the proxy override. The paths are what differ.
        home_start = activity.index("private void openHome()")
        home_end = activity.index("private void openChat()", home_start)
        home_body = activity[home_start:home_end]
        self.assertIn('service.ensureSession("api")', home_body)
        self.assertIn('openLocal("/");', home_body)
        chat_start = activity.index("private void openChat()")
        chat_end = activity.index("private void openDesktop()", chat_start)
        chat_body = activity[chat_start:chat_end]
        self.assertIn('service.ensureSession("api")', chat_body)
        self.assertIn('openLocal("/chat/");', chat_body)
        open_local = activity[activity.index("private void openLocal(String path)"):]
        open_local = open_local[:open_local.index("\n    }\n")]
        self.assertIn('"https://" + dev.g4f.android.LocalOrigin.HOST', open_local)
        self.assertIn('"http://127.0.0.1:" + dev.g4f.android.LocalOrigin.CONTAINER_PORT',
                      open_local)
        self.assertIn("+ path", open_local)
        local_origin = (JAVA.parent / "LocalOrigin.java").read_text(
            encoding="utf-8")
        self.assertIn('public static final String HOST = "g4f.local";', local_origin)
        self.assertIn("public static final int CONTAINER_PORT = 1337;", local_origin)

        # Extra input buttons sit below the terminal stage, not in the tab bar.
        stage_add = activity.index("root.addView(stage, new LinearLayout.LayoutParams(")
        key_add = activity.index("root.addView(keyRow);")
        self.assertLess(stage_add, key_add)
        key_block = activity[activity.index("private View buildKeyRow()"):
                             activity.index("private Button keyButton(")]
        for name in ("esc", "tab", "ctrl", "alt", "left", "up", "down", "right",
                     "home", "end", "ctrlc", "ctrld", "select", "copy", "all",
                     "paste"):
            with self.subTest(key=name):
                self.assertIn('"' + name + '"', key_block)

        # Closing an overlay hides its Close button as well as the WebView.
        self.assertIn("closeButton.setVisibility(View.GONE)", activity)
        # Desktop is the API-served /desktop/ page via openLocal(), never the
        # raw noVNC port.
        desktop_start = activity.index("private void openDesktop()")
        desktop_body = activity[desktop_start:
                                activity.index("private void openStore()", desktop_start)]
        self.assertIn('openLocal("/desktop/");', desktop_body)
        self.assertIn('service.ensureSession("desktop")', desktop_body)
        self.assertNotIn('http://127.0.0.1:6080/', activity)
        # Xvnc/startxfce4 runs as a background session; its PTY must never be
        # rendered as a terminal tab that hides the VNC page.
        self.assertIn('if ("desktop".equals(label)) continue;', activity)
        self.assertIn("private void newShell()", activity)
        self.assertIn('service.newSession("shell")', activity)
        self.assertIn("private void showApi()", activity)
        self.assertIn("private void selectSession(int id)", activity)
        self.assertIn("private void syncSessions()", activity)

        # API and Desktop come up when the container finishes loading, including
        # when an already-installed app reconnects to the foreground service.
        for needle in ("autoStartIfReady()", "autoStartServices()",
                       'ensureSession("api")', "manager.isDesktopInstalled()",
                       "Container stopped", "boolean stopped"):
            with self.subTest(needle=needle):
                self.assertIn(needle, service)
        self.assertIn("[stopped]", view)
        self.assertIn("showProcessExit", view)

        # The API runs with --debug so the bundled GUI is mounted too, and it
        # serves the included noVNC client itself.
        for needle in ("G4F_VNC_PORT", "G4F_NOVNC_DIR", "/usr/share/novnc",
                       "writeLaunchers()", "--debug --no-reload",
                       '"unset PYTHONHOME G4F_PYTHON VIRTUAL_ENV PYTHONPATH\\n"',
                       "installNovncAssets()",
                       'copyAssetTree("container/scripts/novnc", novnc)'):
            with self.subTest(needle=needle):
                self.assertIn(needle, manager)
        launchers = manager[manager.index("public void writeLaunchers()"):
                            manager.index("private void writeApiLauncher()")]
        self.assertIn("writeShellProfile();", launchers)

    def test_desktop_fullscreen_and_display_launcher(self):
        controls = (REPO / "docker" / "novnc-controls.js").read_text(encoding="utf-8")
        for needle in ("btn-fullscreen", "toggleFullscreen", "AndroidDesktop",
                       "setFullscreen", "nativeFullscreen"):
            with self.subTest(needle=needle):
                self.assertIn(needle, controls)

        activity = (JAVA / "ContainerActivity.java").read_text(encoding="utf-8")
        for needle in ('addJavascriptInterface(new DesktopBridge(), "AndroidDesktop")',
                       "onShowCustomView", "onHideCustomView", "showFullscreen",
                       "hideFullscreen", "setAppChromeVisible(false)",
                       "View.SYSTEM_UI_FLAG_FULLSCREEN"):
            with self.subTest(needle=needle):
                self.assertIn(needle, activity)

        launcher = (ASSETS / "scripts" / "g4f-desktop").read_text(encoding="utf-8")
        for needle in ("socket=/tmp/.X11-unix/X1", "lock=/tmp/.X1-lock",
                       "kill -0 \"$vnc_pid\"", "Xvnc :1 -geometry 1280x720",
                       "dbus-run-session -- startxfce4",
                       "XDG_RUNTIME_DIR=/tmp/g4f-desktop-runtime",
                       "Xvnc :1 did not start", "/tmp/.X11-unix",
                       "-rfbport 5901", "Desktop incomplete:"):
            with self.subTest(needle=needle):
                self.assertIn(needle, launcher)

        # One launcher is used by both the apt setup path and writeLaunchers(),
        # which also runs after a prebuilt overlay or a service reconnect.
        provision = (ASSETS / "scripts" / "provision-desktop.sh").read_text(
            encoding="utf-8")
        self.assertIn("cp /g4f-scripts/g4f-desktop /usr/local/bin/g4f-desktop",
                      provision)
        manager = (JAVA / "ContainerManager.java").read_text(encoding="utf-8")
        self.assertIn('copyAssetFile("container/scripts/g4f-desktop", '
                      'new File(bin, "g4f-desktop"))', manager)

    def test_fullscreen_for_chat_and_shell(self):
        activity = (JAVA / "ContainerActivity.java").read_text(encoding="utf-8")
        for needle in ('tabButton("Full"', "private void toggleFullscreen()",
                       "private void updateChromeVisibility()",
                       "private void setNativeFullscreen(boolean enabled)",
                       "fullscreenExitButton", "View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY",
                       "keyRow.setVisibility(View.VISIBLE)",
                       "setNativeFullscreen(false)"):
            with self.subTest(needle=needle):
                self.assertIn(needle, activity)

        # The Full control sits with the fixed tabs, before the shell actions.
        desktop_button = activity.index('addFixedButton("desktop"')
        full_button = activity.index('tabButton("Full"')
        shell_button = activity.index('tabButton("+ Shell"')
        self.assertLess(desktop_button, full_button)
        self.assertLess(full_button, shell_button)

        # Chat/desktop hide every row; a fullscreen shell keeps its key row.
        chrome = activity[activity.index("private void updateChromeVisibility()"):
                          activity.index("/** Fallback for WebViews")]
        self.assertIn("activeTerminal != null && !contentVisible()", chrome)
        self.assertIn("keyRow.setVisibility(View.VISIBLE)", chrome)
        self.assertIn("setAppChromeVisible(false)", chrome)

        # Back leaves fullscreen before leaving the activity or the page.
        back = activity[activity.index("public void onBackPressed()"):
                        activity.index("protected void onDestroy()")]
        self.assertIn("if (nativeFullscreen)", back)
        self.assertIn("setNativeFullscreen(false)", back)

        # The exit overlay is brought back above the terminal/content view.
        self.assertIn("fullscreenExitButton.bringToFront()", activity)
        self.assertIn('fullscreenExitButton.setText("✕ Exit")', activity)

    def test_native_terminal_is_local_and_termux_style(self):
        view = (JAVA / "TerminalView.java").read_text(encoding="utf-8")
        activity = (JAVA / "ContainerActivity.java").read_text(encoding="utf-8")

        for forbidden in ("cdn.jsdelivr.net", "https://", "WebView",
                          "new Terminal("):
            with self.subTest(forbidden=forbidden):
                self.assertNotIn(forbidden, view)
        for needle in ("decodeByte", "charWidth", "handleCsi", "applySgr",
                       "ansi256", "drawText", "Typeface.MONOSPACE",
                       "scrollback", "putCodePoint", "cursorVisible",
                       "sandbox-cli list", "sandbox-cli <tool>", "g4f-go",
                       "showBanner"):
            with self.subTest(needle=needle):
                self.assertIn(needle, view)
        for needle in ("ClipboardManager", "setPrimaryClip", "copyToClipboard",
                       "InputMethodManager", "new TerminalView(this)",
                       "buildKeyRow"):
            with self.subTest(needle=needle):
                self.assertIn(needle, activity)

        # A useful VT100/ANSI subset: SGR colours, cursor addressing, erase and
        # truecolour, which bash, apt and the bundled tools all rely on.
        for sequence in ("case 'm':", "case 'H':", "case 'J':", "case 'K':",
                         "case 38:", "case 48:", "mode == 1049"):
            with self.subTest(sequence=sequence):
                self.assertIn(sequence, view)

        # Termux-style keys are real Android buttons.
        self.assertIn("keys.addView(keyButton(", activity)
        self.assertIn("keyButton(\"Esc\", \"esc\")", activity)
        self.assertIn("keyButton(\"Tab\", \"tab\")", activity)
        self.assertIn("keyButton(\"^C\", \"ctrlc\")", activity)
        self.assertIn("keyButton(\"^D\", \"ctrld\")", activity)

    def test_native_terminal_selection_modifiers_and_scrolling(self):
        view = (JAVA / "TerminalView.java").read_text(encoding="utf-8")
        activity = (JAVA / "ContainerActivity.java").read_text(encoding="utf-8")
        for needle in ("startLongPressSelection", "draggingSelection",
                       "draggingScroll", "scrollOffset", "getSelectedText",
                       "copySelection()", "selectAll()", "isSelected(",
                       "toggleSelectionMode", "selAnchorLine", "selFocusLine",
                       "longPress", "Math.abs(dx) > Math.abs(dy) * 1.5f",
                       "scrollAccum", "cellHeight", "performClick()",
                       "onTouchEvent", "selectionMode"):
            with self.subTest(needle=needle):
                self.assertIn(needle, view)
        # The sticky Ctrl/Alt keys must also apply to characters typed on the
        # hardware keyboard or through the IME (Ctrl+c => 0x03).
        for needle in ("public void sendText(String text)", "c & 0x1f",
                       "\\u001b[1;5", "\\u001b[1;3",
                       "public void sendKey(String name)"):
            with self.subTest(needle=needle):
                self.assertIn(needle, view)
        self.assertIn("void onCopy(String text)", view)
        self.assertIn("copyToClipboard(text)", activity)
        self.assertIn("\"copy\".equals(name)", activity)
        self.assertIn("\"all\".equals(name)", activity)
        self.assertIn("showSoftInput(view", activity)

    def test_android_terminal_has_draggable_selection_pips_and_normal_scroll(self):
        view = (JAVA / "TerminalView.java").read_text(encoding="utf-8")

        # A selection shows two pips that can be grabbed and moved independently.
        # The pips are the platform's own text-selection drawables (the same
        # handles EditText shows), not hand-painted circles.
        for needle in ("draggingHandle", "handleDragsAnchor", "endpointIsAnchor",
                       "handleAt(float x, float y)", "nearHandle(", "moveHandle(",
                       "drawSelectionHandles(Canvas canvas)", "drawHandle(",
                       "android.R.attr.textSelectHandleLeft",
                       "android.R.attr.textSelectHandleRight",
                       "startHandle = handles.getDrawable(0)",
                       "endHandle = handles.getDrawable(1)",
                       "handle.setBounds(left, top, left + width, top + height)",
                       "handle.draw(canvas)",
                       "handleTouchRadius", "selectionBounds()",
                       "autoScrollSelection(float y)"):
            with self.subTest(needle=needle):
                self.assertIn(needle, view)

        # Double tapping a word is a quicker way to start a selection than
        # holding the long-press timeout.
        self.assertIn("DOUBLE_TAP_TIMEOUT_MS", view)
        self.assertIn("boolean doubleTap = now - lastTapTime", view)

        # Natural scrolling: dragging down reveals older lines. The old
        # inverted accumulator must not come back.
        self.assertIn("scrollAccum += y - lastTouchY", view)
        self.assertNotIn("scrollAccum += lastTouchY - y", view)

    def test_android_terminal_selection_opens_context_menu(self):
        view = (JAVA / "TerminalView.java").read_text(encoding="utf-8")

        # The menu is the platform floating ActionMode (like text selection
        # in other apps), anchored to the selection via onGetContentRect,
        # offering Copy/Paste/Select all with the system labels and ids.
        for needle in ("import android.view.ActionMode;",
                       "private ActionMode selectionMenu;",
                       "private void showSelectionMenu()",
                       "private void dismissSelectionMenu()",
                       "selectionMenu = startActionMode(new ActionMode.Callback2()",
                       "}, ActionMode.TYPE_FLOATING);",
                       "menu.add(0, android.R.id.copy, 0, android.R.string.copy)",
                       "menu.add(0, android.R.id.paste, 1, android.R.string.paste)",
                       "menu.add(0, android.R.id.selectAll, 2, android.R.string.selectAll)",
                       "if (id == android.R.id.copy) {",
                       "copySelection();",
                       "} else if (id == android.R.id.paste) {",
                       "listener.onPaste(TerminalView.this);",
                       "} else if (id == android.R.id.selectAll) {",
                       "selectAll();",
                       "public void onGetContentRect(ActionMode mode, View view, Rect outRect)",
                       "int[] bounds = selectionBounds();",
                       "outRect.set(left, (int) lineTop(first)",
                       "selectionMenu.invalidateContentRect()",
                       "selectionMenu.finish();",
                       "if (selectionMenu == mode) selectionMenu = null;",
                       "if (up && getSelectedText() != null) showSelectionMenu();"):
            with self.subTest(needle=needle):
                self.assertIn(needle, view)

        # Gestures must offer actions instead of silently writing the clipboard.
        self.assertNotIn("if (getSelectedText() != null) copySelection();", view)
        # The key-row Copy button remains an explicit way to copy.
        self.assertIn("public boolean copySelection()", view)

    def test_app_store_lists_and_installs_sandbox_tools(self):
        activity = (JAVA / "ContainerActivity.java").read_text(encoding="utf-8")
        service = (JAVA / "ContainerService.java").read_text(encoding="utf-8")
        store = (JAVA / "StoreView.java").read_text(encoding="utf-8")

        # The store is a pinned tab beside Home/Chat/API/Desktop, not a shell
        # command the user has to discover in the terminal banner.
        self.assertIn('addFixedButton("store", "Store", v -> openStore())', activity)
        for needle in ("private void openStore()", "private void ensureStoreView()",
                       "private void reloadStore()",
                       "private void installStoreTool(String tool)",
                       "private void openBinCommand(String command)",
                       "private boolean storeVisible()", "private void hideStore()",
                       "new StoreView.Listener()", "public void onOpenCommand(String command)",
                       'label.startsWith("store-")', 'label.startsWith("bin-")',
                       "if (storeVisible())", "storeView.setVisibility(View.GONE)"):
            with self.subTest(activity=needle):
                self.assertIn(needle, activity)

        # The catalog is read from the container, so new sandbox-cli tools show
        # up without an APK update. Installs run in a visible PTY session.
        for needle in ("public interface StoreListCallback",
                       "public void listStoreTools(",
                       "public int installStoreTool(String tool)",
                       'manager.prootArgv("sandbox-cli list")',
                       "captureSessions", "SAFE_TOOL.matcher(tool).matches()",
                       '"sandbox-cli install " + tool + " </dev/null; exec bash -l"',
                       'startSession("store-" + tool,',
                       "SAFE_BIN = Pattern.compile", "public int openBinCommand(String command)",
                       "SAFE_BIN.matcher(command).matches()",
                       'startSession("bin-" + command, "exec bash -l")',
                       'writeBytes(id, (command + " ").getBytes(StandardCharsets.UTF_8))'):
            with self.subTest(service=needle):
                self.assertIn(needle, service)

        # Every listed id must pass the shell-command validation in the service.
        source = (REPO / "bin" / "sandbox-cli").read_text(encoding="utf-8")
        listing = source[source.index("list_tools() {"):source.index("trap publish_user_bins")]
        listed = re.findall(r"^\s{8}([a-z0-9-]+)\s+\S", listing, re.MULTILINE)
        pattern = re.search(r'SAFE_TOOL = Pattern\.compile\("([^"]+)"\)', service)
        self.assertIsNotNone(pattern)
        self.assertTrue(listed)
        for tool in listed:
            with self.subTest(tool=tool):
                self.assertRegex(tool, "^" + pattern.group(1) + "$")

        for needle in ("Sandbox App Store", "public int getToolsCount()",
                       "public void showTools(String output)",
                       "static List<Tool> parse(String output)",
                       'search.setHint("Search tools")',
                       'badge.setText("built in")',
                       "install.setOnClickListener(v -> listener.onInstall(id))",
                       'BIN_GROUP = "g4f-bin commands"',
                       'terminal.setText("Terminal")',
                       "listener.onOpenCommand(command)"):
            with self.subTest(store=needle):
                self.assertIn(needle, store)

        # The listing must append the container's whole /g4f-bin inventory.
        for needle in ("list_bin_tools", "G4F_BIN_DIR", "g4f-bin commands",
                       "bin_command_description"):
            with self.subTest(sandbox_cli=needle):
                self.assertIn(needle, source)

        android_doc = (REPO / "docs" / "android-container.md").read_text(
            encoding="utf-8")
        self.assertIn("**Store** reads `sandbox-cli list`", android_doc)
        self.assertIn("g4f-bin commands", android_doc)

    def test_native_build_cache_is_not_committed(self):
        ignore = (REPO / ".gitignore").read_text(encoding="utf-8")
        self.assertIn("/projects/android/app/.cxx/", ignore)
        for name in ("CMakeLists.txt", "pty.cpp", "linkfix.cpp"):
            self.assertTrue((CPP / name).is_file(), name)
        cmake = (CPP / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("add_library(g4f_pty SHARED pty.cpp)", cmake)
        self.assertIn("add_library(g4f_linkfix SHARED linkfix.cpp)", cmake)

    def test_proot_is_shipped_as_native_libraries(self):
        # Android forbids execve() from app-writable storage, so PRoot and its
        # static loader must come from the APK's read-only nativeLibraryDir.
        manager = (JAVA / "ContainerManager.java").read_text(encoding="utf-8")
        for needle in ('"libproot.so"', '"libproot_loader.so"',
                       '"PROOT_LOADER="', '"PROOT_TMP_DIR="', 'nativeLibraryDir'):
            with self.subTest(needle=needle):
                self.assertIn(needle, manager)
        self.assertNotIn('new File(runtime, "bin/proot")', manager)
        # Debian images contain absolute symlinks; they must be rewritten to
        # relative links so extraction cannot escape the rootfs.
        self.assertIn('relativeLink(name, entry.getLinkName())', manager)
        self.assertNotIn('getCanonicalPath()', manager)
        # Debian archives start with a "./" root marker; it must be skipped.
        self.assertIn('name == null || name.isEmpty()', manager)
        # Debian packages contain escaped filenames with a literal backslash.
        # It is data on Android, not a path separator, so extraction must not
        # reject it as unsafe.
        self.assertIn('system-systemd\\x2dcryptsetup.slice', manager)
        self.assertIn('if (name == null || name.isEmpty() || name.startsWith("/")) {', manager)
        # Any other unusual entry is skipped with a visible message rather than
        # aborting the whole Desktop overlay install.
        self.assertIn('Log.w("g4f-container", "Skipping unsafe tar entry:', manager)
        self.assertNotIn('throw new IOException("Unsafe tar entry:', manager)
        # Classic mode owns filesDir/app; the container needs its own source
        # tree so a pip install still finds pyproject.toml after Classic extraction.
        self.assertIn('return new File(base, "g4f-src")', manager)
        # assets/g4f holds package contents; wrap them so import g4f works.
        self.assertIn('File packageDir = new File(appDir, "g4f")', manager)
        self.assertIn('copyAssetTree("g4f", packageDir)', manager)
        self.assertIn('"pyproject.toml", "README.md", "requirements.txt"', manager)
        self.assertIn('"G4F_CONTAINER=1"', manager)
        self.assertIn('"PYTHONHOME="', manager)
        self.assertIn('"exec /g4f-bin/g4f-go api --bind 127.0.0.1:"', manager)
        self.assertNotIn('g4f-venv', manager)
        # The old venv image exported these; launchers and the shell profile
        # must clear them so g4f-go uses its own runtime.
        self.assertIn('"unset PYTHONHOME G4F_PYTHON VIRTUAL_ENV PYTHONPATH\\n"', manager)
        self.assertNotIn('copyAssetTree("container/python"', manager)
        self.assertNotIn('PYTHONPATH=/g4f-src', manager)
        self.assertIn('copyAssetFile("container/bin/g4f-go"', manager)
        # Re-extracting over a half-configured rootfs is what caused repeated
        # apt exit 100; every install starts from a clean filesystem.
        self.assertIn("            reset();\n            File rootfsArchive", manager)
        # The generated prebuilt overlay skips apt/pip on the phone; CA certs
        # are installed from the APK so TLS works on the very first session.
        for needle in ('boolean prebuilt = catalog.prebuilt != null;',
                       'download(catalog.prebuilt, overlayArchive, listener)',
                       'extractTarGz(overlayArchive, rootfs, "")',
                       'writeFile(baseMarker, "base provisioning complete\\n")',
                       'installCaBundle()',
                       '"SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt"',
                       '"REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt"',
                       '"CURL_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt"',
                       '"GIT_SSL_CAINFO=/etc/ssl/certs/ca-certificates.crt"',
                       '"NODE_EXTRA_CA_CERTS=/etc/ssl/certs/ca-certificates.crt"',
                       'copyAssetTree("container/bin", binDir)',
                       '"PATH=/g4f-bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"',
                       'resolvConf.getAbsolutePath() + ":/etc/resolv.conf"',
                       'writeShellProfile()',
                       'writeApiLauncher()',
                       '" --debug --no-reload\\n"',
                       'etc/profile.d',
                       'desktopPrebuilt',
                       'catalog.desktopPrebuilt.bytes'):
            with self.subTest(needle=needle):
                self.assertIn(needle, manager)

        script = (ANDROID_PROJECT / "prepare_proot.py").read_text(encoding="utf-8")
        self.assertIn('"libproot.so": "bin/proot"', script)
        self.assertIn('"libproot_loader.so": "libexec/proot/loader"', script)
        self.assertIn('expected_sha256', script)

        gradle = (ANDROID_PROJECT / "app" / "build.gradle").read_text(encoding="utf-8")
        self.assertIn('prepareProotLibs', gradle)
        self.assertIn("prepare_proot.py", gradle)
        self.assertNotIn('preparePythonRuntime', gradle)
        self.assertNotIn("prepare_python.py", gradle)
        self.assertNotIn('container/python', gradle)
        self.assertIn('project.findProperty("containerPythonAbi") ?: "arm64-v8a"', gradle)
        self.assertIn('copyContainerBinAssets', gradle)
        self.assertIn('g4f-go/dist/linux-arm64/g4f-go', gradle)
        self.assertIn('preBuild.dependsOn', gradle)
        # PRoot must be executable on disk, so AGP has to extract native libs.
        self.assertIn('useLegacyPackaging true', gradle)

    def test_release_publishes_termux_g4f_go_asset(self):
        workflow = WORKFLOW.read_text(encoding="utf-8")
        self.assertRegex(workflow, r'go-version:\s*"?[\d.]+"?')
        for needle in ('name: g4f-go-android-arm64',
                       'g4f-go-*-android-arm64.zip',
                       'Android/Termux arm64'):
            with self.subTest(needle=needle):
                self.assertIn(needle, workflow)

    def test_release_android_sdk_setup_avoids_removed_tools_package(self):
        workflow = WORKFLOW.read_text(encoding="utf-8")
        setup = workflow[workflow.index("      - name: Install Android NDK and CMake"):
                         workflow.index("      - name: Decode and verify release keystore")]
        self.assertRegex(setup, r"uses: android-actions/setup-android@v[\d.]+")
        self.assertIn("packages: 'platform-tools'", setup)
        self.assertNotIn("tools platform-tools", setup)
        # CMake is always installed; the ~1 GB NDK is restored from the
        # release cache and only downloaded when the cache missed. Either
        # way both pinned versions must end up installed and exported.
        self.assertRegex(setup, r"uses: actions/cache/restore@v\d+")
        self.assertRegex(setup, r"path: \$\{\{ env\.ANDROID_HOME \}\}/ndk/[\d.]+")
        self.assertRegex(setup, r"key: android-ndk-[\d.]+")
        self.assertRegex(setup, r'packages=\("cmake;[\d.]+"\)')
        self.assertRegex(setup, r'\[ -d "\$\{ANDROID_HOME\}/ndk/[\d.]+" \] '
                                r'\|\| packages\+=\("ndk;[\d.]+"\)')
        self.assertIn('sdkmanager "${packages[@]}"', setup)
        self.assertRegex(setup, r'echo "ANDROID_NDK_HOME=\$\{ANDROID_HOME\}/ndk/[\d.]+"')

    def test_android_build_receives_g4f_go_and_qemu(self):
        # The arm64 container overlay is built by its own job on a native
        # arm64 runner (no QEMU emulation), with Buildx and the Linux g4f-go
        # launcher; the APK job then bundles that overlay plus the g4f-go
        # executables for the container bin/ assets.
        workflow = WORKFLOW.read_text(encoding="utf-8")
        prebundle = workflow[workflow.index("  build-android-prebundle:"):
                             workflow.index("  build-android:")]
        for needle in ('runs-on: ubuntu-24.04-arm',
                       'needs: [prepare, build-g4f-go]',
                       'uses: docker/setup-buildx-action@',
                       'name: Download g4f-go executables',
                       'name: g4f-go',
                       'path: g4f-go/dist',
                       'test -f ../../g4f-go/dist/linux-arm64/g4f-go',
                       'python3 prepare_prebuilt.py --abi arm64-v8a',
                       'test -s app/src/main/assets/container/prebuilt-tgz/'
                       'g4f-trixie-overlay-v4.tgz',
                       'name: Upload container prebundle',
                       'name: android-container-prebundle',
                       'if-no-files-found: error'):
            with self.subTest(prebundle=needle):
                self.assertIn(needle, prebundle)
        # Native arm64 runner: QEMU cross-build emulation must not creep back.
        self.assertNotIn('uses: docker/setup-qemu-action@', prebundle)

        android = workflow[workflow.index("  build-android:"):
                           workflow.index("  # Browser Extension")]
        for needle in ('needs: [prepare, build-g4f-go, build-android-prebundle]',
                       'name: Download g4f-go executables',
                       'path: g4f-go/dist',
                       'test -f g4f-go/dist/linux-arm64/g4f-go',
                       'test -f g4f-go/dist/linux-amd64/g4f-go',
                       'name: Download container prebundle for the APK',
                       'name: android-container-prebundle',
                       'path: projects/android/app/src/main/assets/container',
                       'name: Check container prebundle',
                       'test -s app/src/main/assets/container/prebuilt-tgz/'
                       'g4f-trixie-overlay-v4.tgz',
                       'name: Verify the APK ships the container prebundle'):
            with self.subTest(android=needle):
                self.assertIn(needle, android)
        self.assertNotIn('uses: docker/setup-qemu-action@', android)

    def test_failed_provisioning_is_visible(self):
        service = (JAVA / "ContainerService.java").read_text(encoding="utf-8")
        for needle in ('private volatile String provisioningError;',
                       'return provisioningError;',
                       'tap Install to retry',
                       'isSetupRunning()',
                       'Setup is still running; it cannot be closed',
                       'sessionLabels.put(id, label)',
                       'if (!manager.isProvisioned()) {',
                       'provisionDesktopOnly()',
                       'isProvisioningRunning()',
                       'Desktop setup ', 'incomplete (exit 0)'):
            with self.subTest(needle=needle):
                self.assertIn(needle, service)

    def test_mobile_mcp_server_and_python_bridge(self):
        java_root = JAVA.parent
        server = (java_root / "mcp" / "MobileMcpServer.java").read_text(encoding="utf-8")
        actions = (java_root / "mcp" / "MobileActions.java").read_text(encoding="utf-8")
        app = (java_root / "MobileMcpApplication.java").read_text(encoding="utf-8")
        manifest = (ANDROID_PROJECT / "app" / "src" / "main"
                    / "AndroidManifest.xml").read_text(encoding="utf-8")
        manager = (JAVA / "ContainerManager.java").read_text(encoding="utf-8")
        bootstrap = (ANDROID_PROJECT / "app" / "src" / "main" / "python"
                     / "bootstrap.py").read_text(encoding="utf-8")
        mobile_py = (REPO / "g4f" / "mcp" / "mobile.py").read_text(encoding="utf-8")

        # Native server: loopback only, one JSON-RPC endpoint, MCP lifecycle.
        for needle in ('new InetSocketAddress("127.0.0.1", PORT)',
                       'public static final int PORT = 1338',
                       '"/mcp".equals(path)', 'case "initialize"',
                       'case "tools/list"', 'case "tools/call"',
                       'case "ping"', '"jsonrpc", "2.0"',
                       'executeOnMainThread', 'Forbidden origin'):
            with self.subTest(server=needle):
                self.assertIn(needle, server)

        # POST bodies must be read from the header reader; BufferedReader can
        # have buffered part of the body before the blank header line.
        self.assertIn("byte[] body = readExactly(reader, length)", server)
        self.assertIn("private static byte[] readExactly(Reader reader, int length)", server)

        # Local llama.cpp: the container backend reaches the app-owned
        # llama-server through the bind-mounted socket directory and
        # triggers its start through the mobile MCP tool.
        self.assertIn('add("startLocalLlm"', actions)
        self.assertIn("LocalLlm.ensureRunningAsync()", actions)
        self.assertIn(":/g4f-llama", manager)
        self.assertIn('"LLAMACPP_SOCKET=/g4f-llama/llama.sock"', manager)
        self.assertIn('"LLAMACPP_MODEL="', manager)

        # The seven Google AI Edge Gallery actions keep their exact names.
        for name in ("turnOnFlashlight", "turnOffFlashlight", "createContact",
                     "sendEmail", "showLocationOnMap", "openWifiSettings",
                     "createCalendarEvent"):
            with self.subTest(action=name):
                self.assertIn(f'add("{name}"', actions)
                self.assertIn(f'("{name}"', mobile_py)

        for needle in ("CameraManager.setTorchMode", "ContactsContract.Intents.Insert.ACTION",
                       "Intent.ACTION_SEND", 'Uri.parse("geo:0,0?q="',
                       "Settings.ACTION_WIFI_SETTINGS", "CalendarContract.Events.CONTENT_URI"):
            with self.subTest(action_implementation=needle):
                if needle == "CameraManager.setTorchMode":
                    self.assertIn("setTorchMode(cameraId, enabled)", actions)
                else:
                    self.assertIn(needle, actions)

        # Application-wide lifecycle avoids tying the endpoint to one Activity.
        self.assertIn("android:name=\".MobileMcpApplication\"", manifest)
        self.assertIn("MobileMcpServer.getInstance(this).start()", app)

        # Both app modes enable the Python bridge to the native server.
        self.assertIn('"G4F_MOBILE_MCP=1"', manager)
        self.assertIn('"G4F_MOBILE_MCP_URL=" + MobileMcpServer.ENDPOINT', manager)
        self.assertIn('export G4F_MOBILE_MCP=1', manager)
        self.assertIn('os.environ["G4F_MOBILE_MCP"] = "1"', bootstrap)
        self.assertIn('os.environ.setdefault("G4F_MOBILE_MCP_URL",', bootstrap)

        # Gradle's copyG4fAssets task ships this module into both app modes;
        # the canonical source registers the bridge in the MCP server.
        self.assertIn("G4F_MOBILE_MCP", mobile_py)
        server_py = (REPO / "g4f" / "mcp" / "server.py").read_text(encoding="utf-8")
        self.assertIn("from .mobile import get_mobile_tools", server_py)
        self.assertIn("self.tools.update(get_mobile_tools())", server_py)
        gradle = (ANDROID_PROJECT / "app" / "build.gradle").read_text(encoding="utf-8")
        self.assertIn('from("${rootDir}/../../g4f")', gradle)

        # Chat auto-registers the detected server instead of requiring manual
        # entry in the MCP panel. The chat UI itself is CDN-hosted (g4f.dev/
        # is not in this repo), so the bootstrap is injected from Python:
        # website.py decorates chat HTML with mobile_bootstrap.py's script,
        # which probes the native server and registers it with the loaded
        # MCPClient.
        website = (REPO / "g4f" / "gui" / "server" / "website.py").read_text(
            encoding="utf-8")
        bootstrap = (REPO / "g4f" / "gui" / "server" / "mobile_bootstrap.py").read_text(
            encoding="utf-8")
        self.assertIn("from .mobile_bootstrap import (", website)
        self.assertIn("with_mobile_mcp_bootstrap,", website)
        self.assertIn(
            "return with_mobile_mcp_bootstrap(render(filename, STATIC_URL), filename)",
            website)
        for needle in ("_MOBILE_MCP_BOOTSTRAP", "def mobile_mcp_origin()",
                       "def mobile_mcp_enabled()",
                       "def inject_mobile_mcp_bootstrap(html: str)",
                       "def with_mobile_mcp_bootstrap(result: Any, filename: str)",
                       # Only when the host app enabled the bridge, only chat
                       # HTML, and only once per document.
                       'os.environ.get("G4F_MOBILE_MCP", "")',
                       'if filename != "chat/index" and not filename.endswith(".html"):',
                       'if "g4f-mobile-mcp-auto" in html:',
                       "_MOBILE_MCP_BOOTSTRAP.replace("
                       '"__MOBILE_MCP_ORIGIN__", mobile_mcp_origin())',
                       'os.environ.get("G4F_MOBILE_MCP_URL", '
                       '"http://127.0.0.1:1338/mcp")'):
            with self.subTest(bootstrap=needle):
                self.assertIn(needle, bootstrap)
        # The injected script: loopback-only health probe, verifies all
        # seven actions, dedupes by endpoint, registers "Mobile Actions"
        # as a mobile server and selects its tools.
        for needle in ('<script id="g4f-mobile-mcp-auto">',
                       "var origin = '__MOBILE_MCP_ORIGIN__';",
                       "var endpoint = origin + '/mcp';",
                       "'turnOnFlashlight'", "'createCalendarEvent'",
                       "host === '127.0.0.1'",
                       "fetch(origin + '/health'",
                       "expected.every(function (name)",
                       "client.servers.some(function (server) "
                       "{ return server.url === endpoint; })",
                       "client.addServer({",
                       "name: 'Mobile Actions'",
                       "mobile: true",
                       "tool.serverUrl === endpoint",
                       "client.selectedTools.push(tool.toolId)"):
            with self.subTest(chat=needle):
                self.assertIn(needle, bootstrap)

    def test_classic_bootstrap_downloads_pa_providers_in_background(self):
        # Classic mode calls g4f.gui directly, so it does not pass through the
        # CLI startup hook. Its bootstrap must trigger the same PA download
        # without blocking the first paint on a slow or offline network.
        import importlib.util
        import sys
        import threading
        import time
        import types
        from unittest.mock import patch

        path = (ANDROID_PROJECT / "app" / "src" / "main" / "python"
                / "bootstrap.py")
        spec = importlib.util.spec_from_file_location(
            "g4f_android_bootstrap", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        called = threading.Event()

        def auto_download_pa_providers():
            called.set()
            return []

        fake = types.ModuleType("g4f.mcp.pa_downloader")
        fake.auto_download_pa_providers = auto_download_pa_providers
        fake_g4f = types.ModuleType("g4f")
        fake_g4f.__path__ = []
        fake_mcp = types.ModuleType("g4f.mcp")
        fake_mcp.__path__ = []
        fake_g4f.mcp = fake_mcp
        fake_mcp.pa_downloader = fake

        started = time.monotonic()
        with patch.dict(sys.modules, {
            "g4f": fake_g4f,
            "g4f.mcp": fake_mcp,
            "g4f.mcp.pa_downloader": fake,
        }):
            module._start_pa_download()
            self.assertTrue(called.wait(2), "PA download should start")
        # Starting the thread must not wait for the network request.
        self.assertLess(time.monotonic() - started, 1.5)

        source = path.read_text(encoding="utf-8")
        self.assertIn(
            "from g4f.mcp.pa_downloader import auto_download_pa_providers",
            source,
        )
        self.assertIn("daemon=True", source)


if __name__ == "__main__":
    unittest.main()


class DesktopExitTest(unittest.TestCase):
    def test_desktop_check_follows_links_inside_the_rootfs(self):
        # Debian: /usr/bin/Xvnc -> /etc/alternatives/Xvnc. File.exists()
        # looked for that on the phone and always said "Xvnc missing".
        manager = (JAVA / "ContainerManager.java").read_text(encoding="utf-8")
        for binary in ("Xvnc", "startxfce4"):
            self.assertIn(f'existsInRootfs(rootfs, "usr/bin/{binary}")', manager)
            self.assertNotIn(f'new File(rootfs, "usr/bin/{binary}")', manager)
        # A failed desktop is reported when "setup" installed it, too.
        service = (JAVA / "ContainerService.java").read_text(encoding="utf-8")
        self.assertIn("setupWithDesktop && !manager.isDesktopInstalled()", service)
        self.assertEqual(service.count("reportDesktopProblem(exitCode);"), 2)

    def test_x86_64_container_gets_x86_64_g4f_go(self):
        gradle = (REPO / "projects" / "android" / "app" / "build.gradle").read_text(encoding="utf-8")
        self.assertIn('? "g4f-go/dist/linux-amd64/g4f-go" : "g4f-go/dist/linux-arm64/g4f-go"', gradle)
        self.assertIn('from("${rootDir}/../../${containerG4fGo}")', gradle)

    def test_desktop_setup_exit_zero_without_binaries_is_not_success(self):
        # Device report: "Desktop setup failed (exit 0)". apt exits 0
        # with "already the newest version" when the dpkg database says
        # installed but the binaries never landed (overlay), the script
        # wrote its marker, and only the app's binary check failed.
        installer = (REPO / "bin" / "install-desktop.sh").read_text(
            encoding="utf-8")
        for needle in ("G4F_DESKTOP_BINARIES", "missing_binaries()",
                       "binaries_present()", "--reinstall",
                       "desktop installation incomplete: missing"):
            self.assertIn(needle, installer)
        provision = (ASSETS / "scripts" / "provision-desktop.sh").read_text(
            encoding="utf-8")
        self.assertIn("G4F_DESKTOP_BINARIES='Xvnc startxfce4 xfce4-terminal'", provision)
        # Marker is written only after the binary check.
        self.assertLess(provision.index("desktop provisioning incomplete"),
                        provision.index(".provisioned-desktop"))
        manager = (JAVA / "ContainerManager.java").read_text(encoding="utf-8")
        self.assertIn("desktopInstallProblem()", manager)
        self.assertIn("Xvnc missing", manager)
        service = (JAVA / "ContainerService.java").read_text(encoding="utf-8")
        self.assertIn('"incomplete (exit 0): " + problem', service)
        self.assertNotIn('"Desktop setup failed (exit "', service)

    @unittest.skipUnless(shutil.which("sh"), "needs sh")
    def test_installer_reinstalls_when_binaries_missing(self):
        # Simulate the overlay state: dpkg says installed, apt install
        # is a no-op exit 0, Xvnc/startxfce4 do not exist. Only
        # --reinstall creates them; the installer must use it and then
        # exit 0 with the binaries present.
        with tempfile.TemporaryDirectory() as tmp:
            fakebin = Path(tmp) / "bin"
            fakebin.mkdir()
            (fakebin / "apt-get").write_text(
                "#!/bin/sh\n"
                "case \" $* \" in\n"
                "  *\" --reinstall \"*)\n"
                "    for b in Xvnc startxfce4; do\n"
                "      printf '#!/bin/sh\\nexit 0\\n' > \"$FAKEBIN/$b\"\n"
                "      chmod +x \"$FAKEBIN/$b\"\n"
                "    done ;;\n"
                "esac\n"
                "exit 0\n", encoding="utf-8")
            (fakebin / "dpkg-query").write_text(
                "#!/bin/sh\necho 'install ok installed'\n",
                encoding="utf-8")
            for name in ("apt-get", "dpkg-query"):
                (fakebin / name).chmod(0o755)
            env = dict(os.environ)
            env.update({
                "PATH": f"{fakebin}:{env['PATH']}",
                "FAKEBIN": str(fakebin),
                "G4F_DESKTOP_PACKAGES": "xfce4 tigervnc-standalone-server",
                "G4F_DESKTOP_BINARIES": "Xvnc startxfce4",
                "G4F_DESKTOP_REPAIR": "0",
                "G4F_DESKTOP_LOCK_FILE": str(Path(tmp) / "provision.lock"),
                "G4F_DESKTOP_ETC_DIR": tmp,
                "G4F_DESKTOP_VAR_DIR": tmp,
                "G4F_DESKTOP_RETRY_SLEEP": "0",
            })
            result = subprocess.run(
                ["sh", str(REPO / "bin" / "install-desktop.sh")],
                capture_output=True, text=True, env=env, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout)
            self.assertIn("reinstalling desktop packages", result.stdout)
            self.assertTrue((fakebin / "Xvnc").exists())
            self.assertTrue((fakebin / "startxfce4").exists())

    def test_desktop_failure_surfaces_log_tail(self):
        manager = (JAVA / "ContainerManager.java").read_text(encoding="utf-8")
        service = (JAVA / "ContainerService.java").read_text(encoding="utf-8")
        self.assertIn("usr/bin/Xvnc", manager)
        self.assertIn("desktopLogTail", manager)
        self.assertIn("tee /g4f-scripts/desktop.log", service)
        self.assertIn("manager.desktopLogTail()", service)

    def test_overlay_extraction_does_not_loop_shared_symlinks(self):
        # Base and desktop overlays both ship libbrotli1/gnutls/... .
        # Canonicalizing the final path component resolved an existing
        # libbrotlidec.so.1 symlink to libbrotlidec.so.1.0.9, deleted the
        # real file and recreated the link on top of it as a self-loop;
        # Xvnc died with "libbrotlidec.so.1 ... Error 40" (ELOOP). Only
        # the parent may be canonicalized, and containers extracted by
        # the old code stay distinguishable via the format version.
        manager = (JAVA / "ContainerManager.java").read_text(encoding="utf-8")
        catalog = (JAVA / "ContainerCatalog.java").read_text(encoding="utf-8")
        self.assertIn("Canonicalize only the parent", manager)
        self.assertIn("parent.getCanonicalFile()", manager)
        self.assertNotIn(
            "new File(destinationRoot, relativeName).getCanonicalFile()",
            manager)
        self.assertIn("if (!isSymbolicLink(target))", manager)
        self.assertIn("CONTAINER_FORMAT", catalog)
        self.assertIn("digest.update(CONTAINER_FORMAT", catalog)

    def test_stale_apt_lists_cleared(self):
        # Overlays ship apt lists from build time; trixie-security's
        # InRelease expires after a week and apt then rejects the stale
        # lists. Install and provisioning clear them; the live trixie
        # suites stay (no Valid-Until weakening, no trixie mix).
        manager = (JAVA / "ContainerManager.java").read_text(encoding="utf-8")
        self.assertIn("clearStaleAptLists();", manager)
        self.assertIn('"var/lib/apt/lists"', manager)
        provision = (ASSETS / "scripts" / "provision-base.sh").read_text(encoding="utf-8")
        self.assertIn("clear_stale_apt_lists", provision)
        installer = (REPO / "bin" / "install-desktop.sh").read_text(
            encoding="utf-8")
        self.assertIn('"$VAR_DIR/lib/apt/lists"', installer)
        for text in (manager, provision, installer):
            self.assertNotIn("Check-Valid-Until=false", text)

    def test_stale_account_locks_cleared_before_configure(self):
        # novnc's postinst runs groupadd -g 101 nova; shadow-utils locks
        # /etc/group via a hardlink /etc/group.<pid>. A killed provisioning
        # run leaves it behind and PRoot pid reuse then fails configure
        # with "lock file already used" (exit 82). Repair flows must clear
        # passwd/group/shadow/gshadow pid locks before dpkg --configure -a
        # retries, without touching the passwd-/group- backup files.
        installer = (REPO / "bin" / "install-desktop.sh").read_text(
            encoding="utf-8")
        provision = (ASSETS / "scripts" / "provision-base.sh").read_text(
            encoding="utf-8")
        # The installer roots account paths at $ETC_DIR (default /etc)
        # so lock contention can be simulated in tests; provision-base
        # still spells /etc out.
        for text, prefix in ((installer, "$ETC_DIR"), (provision, "/etc")):
            self.assertIn("clear_account_locks()", text)
            glob = f'"{prefix}"/' if prefix.startswith("$") else f"{prefix}/"
            for needle in (f"{prefix}/.pwd.lock", f"{prefix}/passwd.lock",
                           f"{prefix}/group.lock", f"{prefix}/shadow.lock",
                           f"{prefix}/gshadow.lock", f"{glob}passwd.*",
                           f"{glob}group.*", f"{glob}shadow.*",
                           f"{glob}gshadow.*", "*[!0-9]*"):
                self.assertIn(needle, text)
            self.assertNotIn("rm -f /etc/passwd-", text)
            self.assertNotIn("rm -f /etc/group-", text)
            # Locks are cleared before the first configure, and again
            # immediately before the install-failure configure retry.
            self.assertLess(text.index("\n    clear_account_locks")
                            if text is installer
                            else text.index("\nclear_account_locks"),
                            text.index("\n    dpkg --configure -a")
                            if text is installer
                            else text.index("dpkg --configure -a"))
            self.assertRegex(
                text, r"clear_account_locks\n\s*dpkg --configure -a")
