# G4F Android App

Version 2 opens a **rootless Debian 13 container** on launch. PRoot runs gpt4free
inside that container, an in-app terminal controls shell/API/desktop
sessions, and the graphical desktop is **optional**. The original Chaquopy
in-process chat is still available through the **Classic** button.

Inspired by the architecture of [LinuxOnAndroid](https://github.com/devwithzachary/LinuxOnAndroid)
(PRoot + Android PTY), but implemented independently in this repository. No code
or binaries from that GPL project are copied here; PRoot and its Android support
libraries come from the pinned Termux package repository. PRoot and its loader are
extracted at build time into the APK's native library directory, while the support
libraries are downloaded and verified on first install.

## Container mode (v2)

| Feature | Details |
| --- | --- |
| Distribution | Debian 13 (trixie), official debuerreotype rootfs, SHA-256 pinned |
| Isolation | PRoot user-space chroot, no root, no unlocked bootloader |
| ABIs | `arm64-v8a`, `x86_64` |
| Desktop | Opt-in: XFCE with a D-Bus session, TigerVNC and noVNC at `http://127.0.0.1:1337/desktop/` |
| API | `g4f-go api --bind 127.0.0.1:1337 --debug --no-reload` (bundled GUI at `/chat/`) |
| Terminal | native Android terminal view over a native PTY with Termux-style keys, copy and immersive fullscreen; repo `bin/` commands and Linux `g4f-go` on `PATH` |
| App store | **Store** tab lists every `sandbox-cli list` tool plus every `/g4f-bin` command, with search; installers run in a visible terminal, built-ins are marked `built in`, **Terminal** opens a bundled command ready to run, and **Update system** runs `apt-get update`, `autoremove`, `upgrade` and `autoremove` again in a terminal. g4f-go and gpt4free ship with the APK: after an app update the container's `/g4f-src` and g4f-go are refreshed from it, and new Python dependencies are installed once before the API starts |
| Background | Foreground service + partial wake lock keeps sessions alive |

### First run

1. Launch the app. The launcher opens `G4F Container`.
2. Leave **Desktop** unchecked for a lighter install, or check it to add XFCE.
3. Tap **Install**. The app downloads and verifies the rootfs and PRoot support
   libraries, then extracts the bundled v3 prebundle (CA store, small apt
   packages and a ready g4f-go runtime) from the APK. No apt or CPython
   download is needed. Older APKs without that prebundle run a **setup**
   terminal that installs `ca-certificates`, `sudo`, `git`, `procps` and
   `nano` and runs `g4f-go install -e /g4f-src[api]`. Network failures show a
   retry hint instead of hanging.
4. When setup finishes, the API starts automatically; the Desktop service also
   starts when Desktop was installed. The **Chat**, **API**, **Desktop** and
   **Store** tabs are pinned before the shell tabs and never duplicate.
5. **Store** reads `sandbox-cli list` from the container, shows all tools with
   a search field, and **Install** runs `sandbox-cli install <tool>` in its own
   terminal. The appended `g4f-bin commands` group lists every bundled command;
   **Terminal** opens one at a shell prompt so arguments can be added first.
   New tools and commands appear in the store without an APK update. **+ Shell**
   opens additional terminal tabs, and **Stop** closes all sessions with a
   stopped status instead of an exit error.

The app binds the bundled gpt4free source at `/g4f-src` inside the container, so
the version running in Debian matches the APK version without a separate clone.
No Debian venv is used: the build-time v4 prebundle ships `g4f-go`'s pinned
CPython runtime with the bundled source installed as an editable, builtin
checkout. API, Chat and the terminal all go through `g4f-go`, never through a
hard-coded `python`/venv path. The APK also ships certifi's CA bundle, so HTTPS
works before (and instead of) an apt CA install. If a fallback setup is needed,
its ~60 MB runtime download resumes after an interruption and its output is
kept in `/g4f-scripts/provision-base.log` for troubleshooting. With **Desktop** checked, release APKs download a second
overlay with XFCE, TigerVNC and noVNC from the same GitHub release (about
200 MB, pinned by checksum) instead of running apt on the phone. It is built
together with the bundled one and only fits that one. Without it (local builds,
or the download fails) the app installs the same packages with apt. The Android `g4f-go` build is
not used inside Debian; it needs Android's linker, so the container gets the
Linux arm64 binary instead, with the repo `bin/` commands on `PATH` in login
shells. A pinned static curl is included there too, so `sandbox-cli` can fetch
installers over HTTPS without installing Debian packages on the phone.

> The **Classic** button launches the old Chaquopy server on the same port 1337.
> Stop the container API session first to avoid a port conflict.

## Install (prebuilt APK)

Download `g4f-<version>.apk` (e.g. `g4f-v8.5.9.apk`) from the
[releases page](https://github.com/xtekky/gpt4free/releases) — the APK version
matches the release tag — then:

```bash
adb install -r g4f-v8.5.9.apk
```

Or copy the APK to a phone and open it (enable "Install unknown apps").

Release APKs are signed with the build runner's debug key, so a locally built
APK (signed with your own `~/.android/debug.keystore`) cannot be installed over
one. Android reports this as "App not installed". Uninstall the existing app
once, then install the local build:

```bash
adb uninstall dev.g4f.android
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

Installs coming from the same source keep working afterwards (`adb install -r`).
The same applies in reverse when switching back to a release APK.

Watch startup logs:

```bash
adb logcat | grep -E "g4f-bootstrap|python.std"
```

If startup fails, the WebView shows the error message instead of a white screen.

## Auto-update

Release APKs update themselves from GitHub Releases. On launch the app checks
at most once a day whether a newer release ships `g4f-<version>.apk` (the
**Update** button checks immediately). When one is found, the app offers to
download it, verifies that it is the same package, a higher versionCode and
signed with the same key as the installed app, and hands it to the Android
package installer. Android still asks for confirmation, and the first update
also needs the "install unknown apps" permission for G4F. A version can be
skipped from the update dialog.

The check resolves the newest tag from the `/releases/latest` redirect instead
of the GitHub API (which is rate-limited per IP), and only falls back to the
API when the newest release has no APK asset. Play Store installs are left to
Play, and local builds cannot self-update: their `999999` versionCode and
debug key mean a release APK would be a downgrade signed with a different key
(uninstall once, install the release APK, then self-update works).

## Build from source

Toolchain expected in `~/android-tools` (JDK 17, Gradle 8.7, Android SDK 34,
NDK 26.3.11579264 and CMake 3.22.1 for the native PTY library). The APK uses
the release-hosted container overlay pinned in `catalog.json`, so a normal
build does not need Docker or QEMU. Regenerating the v4 overlay locally with
`gradle copyPrebuiltAssets` needs Docker with BuildKit; arm64 builds need QEMU
registered (for example `docker run --privileged --rm tonistiigi/binfmt --install all`).
Go 1.23+ is needed to build the Linux `g4f-go` launchers that the prebundle and
the container `bin/` directory embed.

`python3 prepare_prebuilt.py --abi arm64-v8a --desktop-url <url>` also builds the
desktop overlay and pins it under that URL; upload the file there yourself.
`tests/desktop_proot.sh` installs and starts the desktop without a phone, and
`tests/desktop_device.py` does it in the real app over adb.

```bash
cd ../../g4f-go && ./build-all.sh linux && cd -
export JAVA_HOME=~/android-tools/jdk
export ANDROID_HOME=~/android-tools/android-sdk
cd android
~/android-tools/gradle-8.7/bin/gradle assembleDebug --no-daemon
# output: app/build/outputs/apk/debug/app-debug.apk
```

The build checks that Brotli is included in the APK for all bundled ABIs
(arm64-v8a, armeabi-v7a, x86_64). Chaquopy builds with a host Python matching
the app's (3.11): put `python3.11` on PATH.
To check an existing APK: `python3 check_brotli.py app/build/outputs/apk/debug/app-debug.apk`.

## Signing key

Android only installs an APK that is signed with the same key as the installed
app. Without a configured key every build (local and CI) uses a throwaway debug
key, so switching builds always requires an uninstall first.

Create one key and reuse it everywhere:

```bash
cd projects/android
./create-keystore.sh              # prompts for a password, default ~/keystores/g4f-release.jks
base64 -w0 ~/keystores/g4f-release.jks   # paste into a GitHub secret
```

Or manually (same password for store and key — PKCS12 keystores, the JDK
default, cannot hold two different ones):

```bash
keytool -genkeypair -v -keystore ~/keystores/g4f-release.jks -alias g4f \
  -keyalg RSA -keysize 2048 -validity 10000 \
  -storepass '<password>' -keypass '<password>' -dname "CN=G4F, O=gpt4free, C=DE"
```

`keytool: keystore password was incorrect` when *creating* a key means the
target file already exists and is opened with a different password. Remove the
leftover file (only if nothing was signed with it yet) or point at a new path;
`keytool -list -keystore <file>` tells you whether the password works.

Keep the keystore out of the repository (`*.jks` / `*.keystore` are ignored).
Then either export the values locally:

```bash
export G4F_KEYSTORE=~/keystores/g4f-release.jks
export G4F_KEYSTORE_PASSWORD=...
export G4F_KEY_ALIAS=g4f                   # optional, defaults to "g4f"
export G4F_KEY_PASSWORD=...                # optional, defaults to the store password
./gradlew assembleRelease                   # or: ../../android-tools/gradle-8.7/bin/gradle assembleRelease
```

or pass `-Pg4fKeystore=... -Pg4fKeystorePassword=... -Pg4fKeyAlias=...`.

For CI, add these repository secrets and `build-android` uses them
automatically when `ANDROID_KEYSTORE_BASE64` is present:

| Secret | Value |
| --- | --- |
| `ANDROID_KEYSTORE_BASE64` | base64 of `g4f-release.jks` |
| `ANDROID_KEYSTORE_PASSWORD` | store password |
| `ANDROID_KEY_ALIAS` | key alias |
| `ANDROID_KEY_PASSWORD` | key password |

Without a keystore the build falls back to the debug key, which keeps plain
`assembleDebug` working. Builds signed with a different key than the installed
app still need `adb uninstall dev.g4f.android` once.

The CI step *Decode and verify release keystore* validates the secrets before
building and names the failing one (`ANDROID_KEYSTORE_PASSWORD`,
`ANDROID_KEY_ALIAS`, `ANDROID_KEY_PASSWORD`). Check the same thing locally:

```bash
# store password opens the keystore?
keytool -list -keystore ~/keystores/g4f-release.jks -storepass "$G4F_KEYSTORE_PASSWORD"
# key alias + key password can read the private key?
keytool -certreq -alias g4f -keystore ~/keystores/g4f-release.jks \
  -storepass "$G4F_KEYSTORE_PASSWORD" -keypass "$G4F_KEY_PASSWORD" >/dev/null && echo key OK
```

`KeytoolException: Failed to read key <alias> ... keystore password was
incorrect` means the key password does not match the store (PKCS12 stores
verify both together). Regenerate with `create-keystore.sh`, which sets both to
the same value, and update all secrets.

## Container architecture (v2)

```
ContainerActivity (launcher)
 ├─ ContainerService (foreground, wake lock)
 │   ├─ ContainerManager: verified downloads → rootfs + support libs + scripts
 │   └─ TerminalSession × N: native PTY → PRoot → /bin/bash inside Debian
 ├─ TerminalView (native) ← PTY output / → keystrokes
 └─ content WebView → /chat/ (1337) or /desktop/ (noVNC on 1337)
```

## Classic mode internals

```
MainActivity (Java)
 ├─ extracts assets/g4f + assets/g4.dev → filesDir/app   (versioned .extracted-N marker)
 ├─ starts Chaquopy Python 3.11
 └─ bootstrap.main(app_root, 1337)  →  g4f.gui Flask server on 127.0.0.1:1337
WebView polls /chat/ until 200, then loads it (2-thread executor: server + poller)
```

## Mobile MCP server (on-device actions)

The app starts a second, loopback-only MCP endpoint at
`http://127.0.0.1:1338/mcp` when the process opens (`MobileMcpApplication`).
It is independent of the g4f API on port 1337 and speaks JSON-RPC 2.0 over HTTP:

```sh
curl http://127.0.0.1:1338/health
curl -X POST http://127.0.0.1:1338/mcp \
  -H 'Content-Type: application/json' \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}'
```

The seven tools mirror Google AI Edge Gallery's `mobileactions` task:

| Tool | Parameters |
| --- | --- |
| `turnOnFlashlight` / `turnOffFlashlight` | none |
| `createContact` | `firstName`, `lastName`, `phoneNumber`, `email` |
| `sendEmail` | `to`, `subject`, `body` |
| `showLocationOnMap` | `location` |
| `openWifiSettings` | none |
| `createCalendarEvent` | `datetime` (`YYYY-MM-DDTHH:MM:SS`), `title` |

Only the flashlight uses a direct device API; the other actions start Android
intents, so the native app shows the draft and the user makes the final choice
(send, save, or cancel). Camera permission is requested on first launch for the
torch. The server only binds `127.0.0.1`, rejects non-local `Origin` headers,
and ignores browser-style preflight requests from other origins.

Both app modes enable the Python bridge (`G4F_MOBILE_MCP=1`,
`G4F_MOBILE_MCP_URL=http://127.0.0.1:1338/mcp`), so these tools also appear in
the regular MCP tool registry used by chat, `agent-tools` and WebMCP. Classic
mode sets the variables in `bootstrap.py`; container mode sets them in the API
launcher, shell profile and PRoot environment. Desktop installs without those
variables keep their original tool list.

When the chat page is opened on a loopback origin, it probes `/health` and
automatically registers a **Mobile Actions** MCP server in the chat MCP panel
(with its tools selected). The bootstrap is injected into the fetched chat HTML
by `g4f.gui.server.website`, so it works even though the GUI assets come from
the CDN. Remote g4f.dev pages never probe local ports.

## Notes

- `chaquopy {}` block is top-level in `app/build.gradle` (Chaquopy 17 DSL)
- Only arm64-v8a and x86_64 ABIs are bundled
- `assembleRelease` uses the optional stable key (see [Signing key](#signing-key)),
  falling back to the debug key; `assembleDebug` always uses the debug key
- Asset extraction version: bump `EXTRACTION_VERSION` in `MainActivity.java` when bundled assets change
- `prepare_proot.py` extracts PRoot and its loader from the pinned `.deb` into `app/src/main/jniLibs` before every build; Android cannot exec binaries from app-writable storage
- `libg4f_linkfix.so` is preloaded into container processes so dpkg can back up `/var/lib/dpkg/status` on kernels where PRoot cannot create hard links in app data
- Startup polls the page it displays (`/chat/`) on a fixed deadline and shows the
  failure (with the HTTP status) instead of spinning forever; the bundled
  `bootstrap.py` sets `G4F_NO_VERSION_CHECK=1` so rendering never waits on PyPI

## Media & clipboard support

- **Image/file upload**: `WebChromeClient.onShowFileChooser` opens the Android picker
- **Mic / camera**: `onPermissionRequest` → runtime permission dialog → `request.grant()`
- **Clipboard**: `navigator.clipboard.writeText/readText` are patched on page load to use a
  native JS bridge (`window.AndroidClipboard` → `ClipboardManager`), so copy/paste works
  reliably inside the WebView
- **Text selection**: long-press works natively; WebView text selection menu is enabled by default
- **System selection menu**: selecting text anywhere on the phone offers **Ask G4F**
  (`ACTION_PROCESS_TEXT`); it opens the Classic chat with the selected text as a prompt
  (stop the container API first, since Classic also binds port 1337)
- **Other apps (e.g. Chrome)**: the chat is also a **Share** target for text/pages
  (`ACTION_SEND`) and an **Open with G4F Chat** target for http/https links
  (`ACTION_VIEW` + `BROWSABLE`) in Chrome's long-press link menu; shared text or
  the link URL is sent to the chat as a prompt
- **Shared files**: files of any type can be shared to **Ask G4F** (`ACTION_SEND` and
  `ACTION_SEND_MULTIPLE`, up to 100 MB each). They are attached to the Classic chat like
  files picked with the paperclip; text shared with them becomes a draft
- **Download folder**: **Downloads** in the container toolbar asks for access and then
  mounts the phone's Download folder at `/sdcard/Download` and `~/Downloads` in new
  terminals. Android 11+ only has "All files access" for that; the container still gets
  no other folder of the shared storage
- **Terminal selection**: the Android floating selection menu offers Copy / Paste /
  Select all, with draggable system-styled handles; terminal text uses regular monospace

## Provider browser automation (CDP)

Providers that need a browser (e.g. Cloudflare) use `CDPSession`. On Android there is no
installable Chrome, so `CDPSession` attaches to the app's own **WebView**:

- `MainActivity` and `ContainerActivity` enable `WebView.setWebContentsDebuggingEnabled(true)`,
  which exposes the DevTools abstract socket `@webview_devtools_remote_<pid>`
- `CDPSession` (mode `webview`, auto-detected on Android or forced with `G4F_BROWSER_MODE=webview`)
  connects to that socket with an aiohttp `UnixConnector` and speaks plain CDP
- In the Debian container the Python process has a different pid, so the app exports
  `G4F_WEBVIEW_DEVTOOLS_SOCKET=webview_devtools_remote_<app pid>` into every session,
  the API launcher and shell profile, and a hand-off file at
  `/g4f-scripts/webview-devtools-socket`; `ContainerActivity` provides the same
  `window.G4FAutomation` bridge as Classic mode
- On close, the session destroys its automation WebView (or navigates the fallback page back)
- Each new CDP target opens in its own **background window** for processing: attached at full size but invisible behind the chat UI, never brought to front or focused, so automation does not steal the screen. `window.G4FAutomation.showTarget(id)` surfaces the window (address bar: back/forward/reload, editable URL with search fallback, close) when a login needs the user, and `hideTarget(id)` sends it back to the background
- Limitation: automation needs the app UI/activity to be running, and sessions cannot run
  in parallel tabs when the app falls back to the single WebView

## Container runtime sources and licenses

The APK bundles only the extracted PRoot executable and loader (from the pinned
Termux package below) in its native library directory. On first install the app
downloads and verifies these exact artifacts:

| Component | Source | License |
| --- | --- | --- |
| Debian 13 rootfs | debuerreotype/docker-debian-artifacts (pinned commit) | Debian free software licenses |
| PRoot 5.1.107.105 | Termux package repository | GPL-2.0-or-later |
| libtalloc 2.6.0 | Termux package repository | GPL-3.0-or-later |
| libandroid-shmem 0.7 | Termux package repository | BSD-3-Clause |
| curl 8.24.0 (static musl) | stunnel/static-curl release | curl (MIT-like) |

Hashes are pinned in `app/src/main/assets/container/catalog.json`; a changed
upstream artifact fails the install instead of being silently accepted. See
`docs/android-container.md` for a deeper walkthrough of the container layout.

**AnonDrop has been granted author⁠⁠⁠ization to distribute the G4F An⁠droid application via the Google⁠ Play Store.⁠⁠⁠⁠**