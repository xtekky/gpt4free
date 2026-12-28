package dev.g4f.android.container;

import android.content.Context;
import android.content.pm.PackageManager;
import android.system.Os;
import android.util.Log;

import dev.g4f.android.mcp.MobileMcpServer;

import org.apache.commons.compress.archivers.ar.ArArchiveEntry;
import org.apache.commons.compress.archivers.ar.ArArchiveInputStream;
import org.apache.commons.compress.archivers.tar.TarArchiveEntry;
import org.apache.commons.compress.archivers.tar.TarArchiveInputStream;
import org.apache.commons.compress.compressors.gzip.GzipCompressorInputStream;
import org.apache.commons.compress.compressors.xz.XZCompressorInputStream;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.List;

/** Downloads, verifies and extracts the Debian rootfs and PRoot runtime. */
public final class ContainerManager {

    public interface ProgressListener {
        void onProgress(String message);
    }

    private static final String ASSETS_VERSION = "container-v2";
    // normalizeEntryName() strips a leading "./" before applying this prefix.
    private static final String TERMUX_PREFIX = "data/data/com.termux/files/usr/";

    private final Context context;
    private final ContainerCatalog catalog;
    private final File base;
    private final File downloads;
    private final File rootfs;
    private final File runtime;
    private final File scripts;
    private final File binDir;
    private final File resolvConf;
    private final File temp;
    private final File nativeLibraryDir;
    private final File installedMarker;
    /** ContainerCatalog.runtimeFingerprint of the libraries in runtime. */
    private final File runtimeStamp;
    /** apkStamp() of the app whose scripts and helpers are in place. */
    private final File appFilesStamp;
    private final String versionName;

    public ContainerManager(Context context) throws IOException, org.json.JSONException {
        this.context = context.getApplicationContext();
        String version = "unknown";
        try {
            version = this.context.getPackageManager()
                    .getPackageInfo(this.context.getPackageName(), 0).versionName;
        } catch (PackageManager.NameNotFoundException ignored) {
            // Keep the fallback when the package manager has no version info.
        }
        this.versionName = version != null ? version : "unknown";
        this.catalog = ContainerCatalog.load(this.context);
        this.base = new File(this.context.getFilesDir(), "container");
        this.downloads = new File(base, "downloads");
        this.rootfs = new File(base, "rootfs");
        this.runtime = new File(base, "runtime");
        this.scripts = new File(base, "scripts");
        this.binDir = new File(base, "bin");
        this.resolvConf = new File(base, "resolv.conf");
        this.temp = new File(base, "tmp");
        String nativeDir = this.context.getApplicationInfo().nativeLibraryDir;
        this.nativeLibraryDir = new File(nativeDir != null
                ? nativeDir
                : new File(this.context.getApplicationInfo().dataDir, "lib").getAbsolutePath());
        this.installedMarker = new File(base, ".installed-" + ASSETS_VERSION);
        this.runtimeStamp = new File(base, ".runtime-stamp");
        this.appFilesStamp = new File(base, ".app-files-stamp");
        base.mkdirs();
        downloads.mkdirs();
        rootfs.mkdirs();
        runtime.mkdirs();
        scripts.mkdirs();
        binDir.mkdirs();
        temp.mkdirs();
        // Bind-mounted into every session: dpkg may replace /etc/resolv.conf
        // while packages are configured, which previously broke apt DNS.
        writeResolvConf();
        // A rootfs whose bin/sh symlink was lost (extraction skips symlink
        // entries it cannot create, and an overlay directory entry can
        // replace the bin symlink) otherwise looks uninstalled forever:
        // install reports ready, then every start says "install first".
        repairShellLink();
        // Older installs used filesDir/app for the container source. Prepare
        // the dedicated tree here as well, so an existing install can recover
        // without a full reinstall.
        ensureG4fSource();
    }

    public ContainerCatalog catalog() {
        return catalog;
    }

    public File rootfsDir() {
        return rootfs;
    }

    public File runtimeDir() {
        return runtime;
    }

    public File scriptsDir() {
        return scripts;
    }

    /** PRoot must be exec'd from the read-only native library directory. */
    public File prootBinary() {
        return new File(nativeLibraryDir, "libproot.so");
    }

    /** The static loader must also be executable from nativeLibraryDir. */
    public File prootLoader() {
        return new File(nativeLibraryDir, "libproot_loader.so");
    }

    /** Dedicated source tree for the container, separate from Classic mode. */
    public File g4fSourceDir() {
        return new File(base, "g4f-src");
    }

    public boolean isInstalled() {
        return installProblem() == null;
    }

    /** Why isInstalled() is false, or null when the container is installed.
     *  The marker's fingerprint is deliberately not compared: a container
     *  from an older app version stays installed. Asking for Install after
     *  an app update deleted everything the user had in the container;
     *  updateAppFiles() refreshes the parts that belong to the app instead.
     *  Naming the missing piece keeps a broken install from looping on
     *  "install first". */
    public String installProblem() {
        if (!prootBinary().exists() || !prootLoader().exists()) {
            return "PRoot native libraries missing from the APK ("
                    + nativeLibraryDir + "); reinstall the full container APK";
        }
        if (!installedMarker.exists()) return "container not installed";
        if (!new File(rootfs, "bin/sh").exists()) {
            return "container shell missing (rootfs/bin/sh) — tap Install";
        }
        return null;
    }

    /** Recreate bin -> usr/bin and usr/bin/sh -> dash when extraction lost
     *  them but the shell itself is present. No-op on a healthy rootfs. */
    private void repairShellLink() {
        File dash = new File(rootfs, "usr/bin/dash");
        if (!dash.exists() || new File(rootfs, "bin/sh").exists()) return;
        try {
            File usrBinSh = new File(rootfs, "usr/bin/sh");
            if (!usrBinSh.exists()) {
                usrBinSh.delete();
                Os.symlink("dash", usrBinSh.getAbsolutePath());
            }
            File bin = new File(rootfs, "bin");
            if (!new File(bin, "sh").exists()) {
                // An empty directory here replaced the symlink during an
                // overlay extraction; a non-empty one is left alone.
                bin.delete();
                if (!bin.exists()) Os.symlink("usr/bin", bin.getAbsolutePath());
            }
        } catch (Exception ignored) {
            // installProblem() will name the missing shell instead.
        }
    }

    /** Drop apt lists shipped inside the overlays. They are a snapshot from
     *  overlay build time: trixie-security's InRelease is only valid for
     *  a week, so weeks later every apt operation that touches the stale
     *  lists fails with "Release file ... is expired" until a successful
     *  apt-get update replaces them. The suites themselves are live
     *  (deb.debian.org trixie/trixie-updates/trixie-security), so
     *  deleting the snapshot and letting the first update fetch fresh
     *  lists is enough; no Valid-Until check needs weakening. */
    private void clearStaleAptLists() {
        File lists = new File(rootfs, "var/lib/apt/lists");
        File[] entries = lists.listFiles();
        if (entries == null) return;
        for (File entry : entries) {
            if (!"auxfiles".equals(entry.getName())
                    && !"lock".equals(entry.getName())) {
                deleteRecursively(entry);
            }
        }
    }

    /** True when the app was updated since its files were last put next to
     *  the container, or when a library download is still outstanding. */
    public boolean needsAppFilesUpdate() {
        return isInstalled() && (!apkStamp().equals(readStamp(appFilesStamp))
                || !runtimeIsCurrent());
    }

    /** Installs from before the runtime stamp are current when the whole
     *  catalog is still the one they were made from. */
    private boolean runtimeIsCurrent() {
        String stamp = readStamp(runtimeStamp);
        return stamp != null ? catalog.runtimeFingerprint.equals(stamp)
                : catalog.fingerprint.equals(readStamp(installedMarker));
    }

    /** Bring an existing container up to date after an app update: scripts,
     *  /g4f-bin helpers and PRoot's libraries. The Debian system (rootfs)
     *  with the user's files and packages is never deleted or re-extracted.
     *  Must run before any session starts. */
    public void updateAppFiles(ProgressListener listener) throws Exception {
        synchronized (ContainerManager.class) {
            if (!needsAppFilesUpdate()) return;
            listener.onProgress("Updating the container after the app update…");
            if (!apkStamp().equals(readStamp(appFilesStamp))) {
                // Overwrites file by file, so the .provisioned-* markers and
                // logs in scripts survive.
                copyAssetTree("container/scripts", scripts);
                copyAssetTree("container/bin", binDir);
                writeFile(appFilesStamp, apkStamp() + "\n");
            }
            if (!runtimeIsCurrent()) {
                try {
                    updateRuntime(listener);
                } catch (IOException error) {
                    // Offline, for example. The old libraries stay in place
                    // and the next app start tries again.
                    Log.w("g4f-container", "PRoot libraries not updated", error);
                }
            }
        }
    }

    /** Replace PRoot's libraries only once the new ones are fully extracted. */
    private void updateRuntime(ProgressListener listener) throws Exception {
        File tallocDeb = new File(downloads, "libtalloc.deb");
        File shmemDeb = new File(downloads, "libandroid-shmem.deb");
        // No retries: the container must start without waiting for a network.
        downloadOnce(catalog.libtalloc, tallocDeb, listener);
        downloadOnce(catalog.libandroidShmem, shmemDeb, listener);
        File fresh = new File(base, "runtime.new");
        deleteRecursively(fresh);
        fresh.mkdirs();
        extractDeb(tallocDeb, fresh);
        extractDeb(shmemDeb, fresh);
        // Copied over the old tree by rename, so an interruption never leaves
        // the container without libraries.
        moveTree(fresh, runtime);
        deleteRecursively(fresh);
        writeFile(runtimeStamp, catalog.runtimeFingerprint + "\n");
    }

    /** Move every file and link of a tree over another one, replacing files
     *  of the same name atomically and keeping the rest. */
    private static void moveTree(File from, File to) throws IOException {
        File[] children = from.listFiles();
        if (children == null) throw new IOException("Cannot read " + from);
        to.mkdirs();
        for (File child : children) {
            File target = new File(to, child.getName());
            if (child.isDirectory() && !isSymbolicLink(child)) {
                moveTree(child, target);
            } else if (!child.renameTo(target)) {
                throw new IOException("Could not replace " + target);
            }
        }
    }

    public boolean isDesktopInstalled() {
        return desktopInstallProblem() == null;
    }

    /** Why isDesktopInstalled() is false, or null when the desktop is
     *  really there. The marker alone survived overlays that never
     *  landed the desktop binaries; starting then died with a bare
     *  "exited with code 1", and a provisioning run whose apt step was
     *  a no-op (dpkg database present, binaries missing) exited 0 and
     *  read as "Desktop setup failed (exit 0)". Naming the missing
     *  piece makes that state actionable instead of contradictory.
     *  Links are followed inside the rootfs: a broken/looping link counts
     *  as missing here exactly as it would fail to exec. */
    public String desktopInstallProblem() {
        if (!new File(scripts, ".provisioned-desktop").exists()) {
            return "desktop not provisioned";
        }
        if (!existsInRootfs(rootfs, "usr/bin/Xvnc")) {
            return "Xvnc missing (rootfs/usr/bin/Xvnc)";
        }
        if (!existsInRootfs(rootfs, "usr/bin/startxfce4")) {
            return "startxfce4 missing (rootfs/usr/bin/startxfce4)";
        }
        return null;
    }

    /** Like File.exists(), but absolute links start at the rootfs.
     *  Debian's alternatives are absolute links (Xvnc ->
     *  /etc/alternatives/Xvnc -> /usr/bin/Xtigervnc). File.exists() looked
     *  for /etc/alternatives on the phone, so every desktop installed by
     *  apt was reported as "Desktop setup incomplete: Xvnc missing". */
    static boolean existsInRootfs(File rootfs, String path) {
        for (int links = 0; links < 20; links++) {
            File file = new File(rootfs, path);
            if (!isSymbolicLink(file)) return file.exists();
            String target;
            try {
                target = Os.readlink(file.getAbsolutePath());
            } catch (Exception e) {
                return false;
            }
            int slash = path.lastIndexOf('/');
            path = target.startsWith("/") || slash < 0
                    ? target : path.substring(0, slash + 1) + target;
        }
        return false; // a loop
    }

    /** Last lines of the desktop session log, for error messages. */
    public String desktopLogTail() {
        return logTail("desktop.log");
    }

    /** Last lines of the desktop provisioning log, for error messages. */
    public String provisionDesktopLogTail() {
        return logTail("provision-desktop.log");
    }

    private String logTail(String name) {
        File log = new File(scripts, name);
        if (!log.isFile()) return "";
        try (java.io.RandomAccessFile in = new java.io.RandomAccessFile(log, "r")) {
            long start = Math.max(0, in.length() - 8192);
            in.seek(start);
            byte[] buffer = new byte[(int) (in.length() - start)];
            in.readFully(buffer);
            String[] lines = new String(buffer, StandardCharsets.UTF_8).split("\n");
            StringBuilder tail = new StringBuilder();
            for (int i = Math.max(0, lines.length - 6); i < lines.length; i++) {
                String line = lines[i].trim();
                if (line.isEmpty()) continue;
                if (tail.length() > 0) tail.append(" | ");
                tail.append(line);
            }
            String result = tail.toString();
            return result.length() > 600
                    ? result.substring(result.length() - 600) : result;
        } catch (IOException e) {
            return "";
        }
    }

    public boolean isProvisioned() {
        return new File(scripts, ".provisioned-base").exists();
    }

    /** Download and unpack everything needed to start a container.
     *  When a prebuilt overlay is pinned in the catalog, apt/pip provisioning
     *  is skipped entirely; otherwise it runs in a visible terminal session. */
    public void install(boolean withDesktop, ProgressListener listener) throws Exception {
        synchronized (ContainerManager.class) {
            // Without the APK's PRoot libraries isInstalled() can never
            // become true; fail before wiping/downloading instead of
            // reporting "ready" and then "install the container first".
            if (!prootBinary().exists() || !prootLoader().exists()) {
                throw new IOException(installProblem());
            }
            // Start from a clean filesystem. Re-extracting over a rootfs left by
            // an interrupted apt run can restore a half-configured dpkg database.
            reset();
            File rootfsArchive = new File(downloads, "rootfs.tar.gz");
            File tallocDeb = new File(downloads, "libtalloc.deb");
            File shmemDeb = new File(downloads, "libandroid-shmem.deb");
            File overlayArchive = new File(downloads, "g4f-prebuilt.tar.gz");
            File desktopArchive = new File(downloads, "g4f-desktop.tar.gz");
            boolean prebuilt = catalog.prebuilt != null;
            boolean desktopPrebuilt = withDesktop && catalog.desktopPrebuilt != null;

            listener.onProgress("Downloading Debian rootfs (" +
                    (catalog.rootfs.bytes / (1024 * 1024)) + " MB)");
            download(catalog.rootfs, rootfsArchive, listener);

            // PRoot and its loader are bundled as native libraries in the APK:
            // Android refuses to exec files from app-writable storage.
            listener.onProgress("Downloading PRoot libraries");
            download(catalog.libtalloc, tallocDeb, listener);
            download(catalog.libandroidShmem, shmemDeb, listener);

            if (prebuilt) {
                String verb = catalog.prebuilt.url.startsWith("asset:")
                        ? "Preparing bundled" : "Downloading";
                listener.onProgress(verb + " prebuilt g4f overlay (" +
                        (catalog.prebuilt.bytes / (1024 * 1024)) + " MB)");
                download(catalog.prebuilt, overlayArchive, listener);
            }
            if (desktopPrebuilt) {
                listener.onProgress("Downloading prebuilt desktop overlay (" +
                        (catalog.desktopPrebuilt.bytes / (1024 * 1024)) + " MB)");
                try {
                    download(catalog.desktopPrebuilt, desktopArchive, listener);
                } catch (IOException error) {
                    // The service installs the desktop with apt instead.
                    Log.w("g4f-container", "Desktop overlay unavailable", error);
                    listener.onProgress("Prebuilt desktop unavailable ("
                            + error.getMessage() + "); installing it with apt");
                    desktopPrebuilt = false;
                }
            }

            listener.onProgress("Extracting Debian rootfs");
            extractTarGz(rootfsArchive, rootfs, "");

            listener.onProgress("Installing PRoot libraries");
            extractDeb(tallocDeb, runtime);
            extractDeb(shmemDeb, runtime);

            listener.onProgress("Preparing container configuration");
            writeResolvConf();
            writeShellProfile();
            copyAssetTree("container/scripts", scripts);
            deleteRecursively(binDir);
            binDir.mkdirs();
            copyAssetTree("container/bin", binDir);
            ensureG4fSource();

            // g4f-go provisions the container's CPython runtime on first use;
            // the APK no longer carries a Debian Python tree or a venv.

            File baseMarker = new File(scripts, ".provisioned-base");
            if (prebuilt) {
                listener.onProgress("Extracting prebuilt g4f overlay");
                extractTarGz(overlayArchive, rootfs, "");
                writeFile(baseMarker, "base provisioning complete\n");
            } else {
                baseMarker.delete();
            }
            // The prebuilt overlay predates the corrected CLI syntax and used
            // a separate websockify server; always write our own launchers.
            writeLaunchers();

            File desktopMarker = new File(scripts, ".provisioned-desktop");
            if (desktopPrebuilt) {
                listener.onProgress("Extracting prebuilt desktop overlay");
                extractTarGz(desktopArchive, rootfs, "");
                desktopArchive.delete();
                installNovncAssets();
                writeFile(desktopMarker, "desktop provisioning complete\n");
            } else {
                desktopMarker.delete();
            }
            // The desktop overlay also ships the old websockify launcher, so
            // re-apply our /desktop relay launcher after extracting it.
            writeLaunchers();
            repairShellLink();
            clearStaleAptLists();
            writeFile(runtimeStamp, catalog.runtimeFingerprint + "\n");
            writeFile(appFilesStamp, apkStamp() + "\n");
            writeFile(installedMarker, catalog.fingerprint + "\n");
            // Never report ready for an install isInstalled() rejects:
            // that looped reinstall -> "install the container first".
            String problem = installProblem();
            if (problem != null) {
                installedMarker.delete();
                throw new IOException("Install incomplete: " + problem);
            }
            listener.onProgress(prebuilt
                    ? (desktopPrebuilt ? "Container and desktop ready"
                        : withDesktop ? "Container ready. Installing desktop…" : "Container ready")
                    : (withDesktop
                        ? "Container ready. Provisioning base system and desktop…"
                        : "Container ready. Provisioning base system…"));
        }
    }

    /** Clear the installed state so the next install re-downloads everything.
     *  Downloads, scripts, bin and tmp go too: stale .deb/archives from a
     *  previous catalog and stale asset files (including file-vs-directory
     *  leftovers from an older APK) otherwise survive an update and can
     *  break the reinstall that is supposed to replace them. */
    public void reset() {
        installedMarker.delete();
        runtimeStamp.delete();
        appFilesStamp.delete();
        deleteRecursively(rootfs);
        deleteRecursively(runtime);
        deleteRecursively(g4fSourceDir());
        deleteRecursively(downloads);
        deleteRecursively(scripts);
        deleteRecursively(binDir);
        deleteRecursively(temp);
        rootfs.mkdirs();
        runtime.mkdirs();
        downloads.mkdirs();
        scripts.mkdirs();
        binDir.mkdirs();
        temp.mkdirs();
    }

    /** The phone's Download folder, once the user allowed it. Nothing else of
     *  the shared storage: the permission covers photos and documents too. */
    private void bindDownloads(List<String> argv) {
        File folder = DownloadsAccess.folder();
        if (!DownloadsAccess.granted(context) || !folder.isDirectory()) return;
        argv.add("-b");
        argv.add(folder.getAbsolutePath() + ":" + DownloadsAccess.CONTAINER_PATH);
        // Also ~/Downloads, unless that would hide files the user has there.
        File home = new File(rootfs, "root/Downloads");
        String[] entries = home.list();
        if (entries == null || entries.length == 0) {
            argv.add("-b");
            argv.add(folder.getAbsolutePath() + ":/root/Downloads");
        }
    }

    /** Build the argv used to launch PRoot with a command inside Debian. */
    public String[] prootArgv(String shellCommand) {
        List<String> argv = new ArrayList<>();
        argv.add(prootBinary().getAbsolutePath());
        argv.add("--kill-on-exit");
        argv.add("-0");
        argv.add("-r");
        argv.add(rootfs.getAbsolutePath());
        argv.add("-b");
        argv.add("/dev");
        argv.add("-b");
        argv.add("/proc");
        argv.add("-b");
        argv.add("/sys");
        bindDownloads(argv);
        argv.add("-b");
        argv.add(g4fSourceDir().getAbsolutePath() + ":/g4f-src");
        argv.add("-b");
        argv.add(scripts.getAbsolutePath() + ":/g4f-scripts");
        argv.add("-b");
        argv.add(nativeLibraryDir.getAbsolutePath() + ":/g4f-native");
        argv.add("-b");
        argv.add(binDir.getAbsolutePath() + ":/g4f-bin");
        // On-device llama.cpp: the app process owns llama-server and its
        // Unix socket; bind the socket directory so the container's
        // LlamaCpp provider can reach it (LLAMACPP_SOCKET below). Starting
        // it is triggered through the mobile MCP startLocalLlm tool.
        argv.add("-b");
        argv.add(dev.g4f.android.LocalLlm.dataDir(context).getAbsolutePath()
                + ":/g4f-llama");
        argv.add("-b");
        argv.add(resolvConf.getAbsolutePath() + ":/etc/resolv.conf");
        argv.add("-w");
        argv.add("/root");
        argv.add("/bin/bash");
        argv.add("-lc");
        // PRoot itself starts before the container mount exists, so the shim
        // has to be enabled by the shell inside the container, not by the
        // host environment.
        argv.add("export LD_PRELOAD=/g4f-native/libg4f_linkfix.so; "
                + shellCommand);
        return argv.toArray(new String[0]);
    }

    /** Environment for the PRoot process (passed to the native PTY layer). */
    public String[] prootEnv() {
        return new String[] {
                "HOME=/root",
                "PATH=/g4f-bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
                // g4f-go downloads and manages the CPython runtime inside the
                // container; no external interpreter or PYTHONPATH is needed.
                "G4F_CONTAINER=1",
                // Provider automation attaches to this app's WebView DevTools
                // socket. The container's Python process has a different pid,
                // so hand it the app process' abstract socket name.
                "G4F_WEBVIEW_DEVTOOLS_SOCKET=webview_devtools_remote_"
                        + android.os.Process.myPid(),
                "PYTHONHOME=",
                "TERM=xterm-256color",
                "LANG=C.UTF-8",
                "PROOT_LOADER=" + prootLoader().getAbsolutePath(),
                "PROOT_TMP_DIR=" + temp.getAbsolutePath(),
                "LD_LIBRARY_PATH=" + new File(runtime, "lib").getAbsolutePath(),
                "ANDROID_ROOT=/system",
                "TMPDIR=/tmp",
                "G4F_VERSION=" + versionName,
                "G4F_NO_VERSION_CHECK=1",
                // The Debian rootfs has no trust store until apt installs one,
                // so point every TLS client at the CA bundle from the APK.
                "SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt",
                "REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt",
                "CURL_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt",
                "GIT_SSL_CAINFO=/etc/ssl/certs/ca-certificates.crt",
                "NODE_EXTRA_CA_CERTS=/etc/ssl/certs/ca-certificates.crt",
                "G4F_MOBILE_MCP=1",
                "G4F_MOBILE_MCP_URL=" + MobileMcpServer.ENDPOINT,
                "LLAMACPP_SOCKET=/g4f-llama/llama.sock",
                "LLAMACPP_MODEL=" + dev.g4f.android.LocalLlm.MODEL_NAME
        };
    }

    /** Install the APK's CA bundle so TLS works before apt provisioning. */
    private void installCaBundle() throws IOException {
        File bundled = new File(scripts, "ca-certificates.crt");
        try {
            // Refresh from the APK so an app update also repairs old containers.
            copyAssetFile("container/scripts/ca-certificates.crt", bundled);
        } catch (IOException missing) {
            return;
        }
        chmod(bundled, 0644);
        File target = new File(rootfs, "etc/ssl/certs/ca-certificates.crt");
        target.getParentFile().mkdirs();
        // dpkg may leave a dangling symlink at the canonical bundle path.
        target.delete();
        copyFile(bundled, target);
        chmod(target, 0644);
    }

    private void writeResolvConf() throws IOException {
        String contents = "nameserver 1.1.1.1\nnameserver 8.8.8.8\n" +
                "options timeout:5 attempts:3\n";
        // The bind-mounted copy survives dpkg rewriting /etc/resolv.conf
        // inside the container during apt installs.
        writeFile(resolvConf, contents);
        File etc = new File(rootfs, "etc");
        etc.mkdirs();
        writeFile(new File(etc, "resolv.conf"), contents);
        writeFile(new File(etc, "hosts"),
                "127.0.0.1 localhost\n::1 localhost\n");
    }

    /** Written into /g4f-src when an app update replaced the source: the API
     *  launcher reinstalls the Python dependencies once, then removes it. */
    static final String REINSTALL_DEPS_FLAG = ".reinstall-deps";

    /** Same install as provision-base.sh: API extras plus the Flask GUI deps. */
    static final String G4F_INSTALL_COMMAND =
            "/g4f-bin/g4f-go install -e \"/g4f-src[api]\" flask werkzeug asgiref pillow";

    /** Shell step run before the API starts: after an app update replaced
     *  /g4f-src, install its (possibly new) dependencies once. On failure
     *  (e.g. offline) the flag stays for the next start and the API runs
     *  anyway. */
    static String refreshDependenciesShell() {
        String flag = "/g4f-src/" + REINSTALL_DEPS_FLAG;
        return "if [ -f " + flag + " ]; then "
                + "echo 'Updating gpt4free dependencies after the app update…'; "
                + G4F_INSTALL_COMMAND + " && rm -f " + flag + "; "
                + "fi";
    }

    private void ensureG4fSource() throws IOException {
        File appDir = g4fSourceDir();
        File marker = new File(appDir, ".container-src-v4");
        File stampFile = new File(appDir, ".apk-stamp");
        String stamp = apkStamp();
        boolean existing = marker.exists();
        if (existing && stamp.equals(readStamp(stampFile))) {
            return;
        }
        // Copied again after every app install or update, so the container
        // runs the gpt4free that ships with the app. The install is editable,
        // so the new code is live at once; only new dependencies need pip.
        //
        // The Gradle copyG4fAssets task also drops pyproject.toml and README.md into
        // assets/g4f, so this becomes a pip-installable source tree. It lives
        // outside filesDir/app because Classic mode extracts its own tree there.
        deleteRecursively(appDir);
        appDir.mkdirs();
        // assets/g4f contains the *contents* of the g4f package plus the
        // pip-installable metadata. Wrap the package in g4f/ for "import g4f",
        // then lift pyproject.toml and friends to the source root for pip.
        File packageDir = new File(appDir, "g4f");
        copyAssetTree("g4f", packageDir);
        for (String name : new String[] { "pyproject.toml", "README.md", "requirements.txt" }) {
            copyFile(new File(packageDir, name), new File(appDir, name));
        }
        // A fresh install is provisioned by provision-base.sh; an update of an
        // existing tree only needs the dependencies refreshed.
        if (existing) new File(appDir, REINSTALL_DEPS_FLAG).createNewFile();
        writeFile(stampFile, stamp + "\n");
        marker.createNewFile();
    }

    private static String readStamp(File file) {
        if (!file.isFile()) return null;
        // java.nio.file.Files is API 26+; minSdk is 24, where it throws
        // NoSuchMethodError and every install looked uninstalled.
        try (InputStream in = new FileInputStream(file)) {
            java.io.ByteArrayOutputStream out = new java.io.ByteArrayOutputStream();
            byte[] buffer = new byte[4096];
            int count;
            while ((count = in.read(buffer)) != -1) out.write(buffer, 0, count);
            return new String(out.toByteArray(), StandardCharsets.UTF_8).trim();
        } catch (IOException e) {
            return null;
        }
    }

    /** A download that fails the same way every time. */
    private static final class PermanentDownloadException extends IOException {
        PermanentDownloadException(String message) {
            super(message);
        }
    }

    /** Download with retries: one HTTP 503 or a short loss of the connection
     *  must not abort the whole install. */
    private void download(ContainerCatalog.Asset asset, File destination,
                          ProgressListener listener) throws Exception {
        int attempts = 4;
        for (int attempt = 1; ; attempt++) {
            try {
                downloadOnce(asset, destination, listener);
                return;
            } catch (IOException error) {
                if (attempt == attempts || asset.url.startsWith("asset:")
                        || error instanceof PermanentDownloadException) {
                    throw error;
                }
                int seconds = 3 << (attempt - 1);
                Log.w("g4f-container", "Download failed, attempt " + attempt
                        + "/" + attempts, error);
                listener.onProgress("Download failed, trying again in "
                        + seconds + " s");
                Thread.sleep(seconds * 1000L);
            }
        }
    }

    private void downloadOnce(ContainerCatalog.Asset asset, File destination,
                              ProgressListener listener) throws Exception {
        HttpURLConnection connection = null;
        InputStream source;
        String verb = asset.url.startsWith("asset:") ? "Bundled " : "Downloaded ";
        // The v3 prebundle is generated into the APK assets at build time, so
        // installing it must not require a second multi-megabyte download.
        if (asset.url.startsWith("asset:")) {
            String path = asset.url.substring("asset:".length());
            try {
                source = context.getAssets().open(path);
            } catch (IOException missing) {
                throw new IOException("Missing bundled asset " + path
                        + "; rebuild the APK so prepare_prebuilt.py runs", missing);
            }
        } else {
            connection = (HttpURLConnection) new URL(asset.url).openConnection();
            connection.setConnectTimeout(20_000);
            connection.setReadTimeout(60_000);
            connection.setInstanceFollowRedirects(true);
            connection.setRequestProperty("User-Agent", "g4f-android-container/2.0");
            connection.connect();
            int status = connection.getResponseCode();
            if (status < 200 || status >= 300) {
                String message = "HTTP " + status + " for " + asset.url;
                if (status < 500 && status != 408 && status != 429) {
                    throw new PermanentDownloadException(message);
                }
                throw new IOException(message);
            }
            source = connection.getInputStream();
        }
        try {
            File partial = new File(downloads, destination.getName() + ".part");
            MessageDigest digest = MessageDigest.getInstance("SHA-256");
            try (InputStream in = source;
                 OutputStream out = new FileOutputStream(partial)) {
                byte[] buffer = new byte[64 * 1024];
                int count;
                long total = 0;
                while ((count = in.read(buffer)) != -1) {
                    out.write(buffer, 0, count);
                    digest.update(buffer, 0, count);
                    total += count;
                    if (asset.bytes > 0 && total % (4 * 1024 * 1024) < buffer.length) {
                        listener.onProgress(verb + (total / (1024 * 1024)) + "/" +
                                (asset.bytes / (1024 * 1024)) + " MB");
                    }
                }
            }
            String actual = hex(digest.digest());
            if (!actual.equalsIgnoreCase(asset.sha256)) {
                partial.delete();
                throw new PermanentDownloadException("Checksum mismatch for " + destination.getName() +
                        ": expected " + asset.sha256 + ", got " + actual);
            }
            if (destination.exists()) destination.delete();
            if (!partial.renameTo(destination)) {
                throw new IOException("Could not move " + partial + " to " + destination);
            }
        } finally {
            if (connection != null) connection.disconnect();
        }
    }

    /** Install the branded noVNC client used by the API's /desktop/ route. */
    public void installNovncAssets() throws IOException {
        File novnc = new File(rootfs, "usr/share/novnc");
        deleteRecursively(novnc);
        novnc.mkdirs();
        // Gradle generates the full branded client under scripts/novnc so the
        // same asset tree also feeds G4F_DESKTOP_NOVNC_ASSETS during apt setup.
        copyAssetTree("container/scripts/novnc", novnc);
    }

    /** Re-apply our profile and launchers after install, overlay or reconnect. */
    public void writeLaunchers() throws IOException {
        // The API session can be started without prootEnv() (for example after
        // a reconnect). Record the app pid in the bind-mounted scripts dir so
        // g4f can still find @webview_devtools_remote_<app pid>; a shell probe
        // of /proc/net/unix is not reliable on modern Android.
        writeFile(new File(scripts, "webview-devtools-socket"),
                "webview_devtools_remote_" + android.os.Process.myPid() + "\n");
        // Older installs must also pick up new environment fixes (for example
        // clearing PYTHONHOME), so refresh the profile on every reconnect.
        writeShellProfile();
        writeApiLauncher();
        writeDesktopLauncher();
        // g4f-go itself carries part of that fix. Refreshing it from the APK
        // repairs existing containers after an app update without a full
        // reinstall; copyAssetFile keeps the executable bit. The APK is the
        // only source of g4f-go, so it always matches the bundled g4f.
        copyAssetFile("container/bin/g4f-go", new File(binDir, "g4f-go"));
        installCaBundle();
    }

    /** Changes with every app install or update, also for local builds. */
    private String apkStamp() {
        try {
            android.content.pm.PackageInfo info = context.getPackageManager()
                    .getPackageInfo(context.getPackageName(), 0);
            return info.versionName + "/" + info.lastUpdateTime;
        } catch (Exception e) {
            return "unknown/" + System.currentTimeMillis();
        }
    }

    /** g4f's --bind option takes one host:port value, not separate --port. */
    private void writeApiLauncher() throws IOException {
        File bin = new File(rootfs, "usr/local/bin");
        bin.mkdirs();
        File launcher = new File(bin, "g4f-api");
        // The API itself serves the included noVNC client at /desktop/ when
        // G4F_VNC_PORT points at the Xvnc display. This avoids a second HTTP
        // server (websockify) and keeps the Desktop tab on the API port.
        writeFile(launcher, "#!/bin/sh\n" +
                // A stale PYTHONHOME breaks CPython before its encodings package
                // loads, and an inherited G4F_PYTHON from the old venv image
                // would bypass g4f-go's own runtime. Clear both.
                "unset PYTHONHOME G4F_PYTHON VIRTUAL_ENV PYTHONPATH\n" +
                // Provider automation in the API must see the app's WebView
                // even when the PTY session did not inherit prootEnv().
                "export G4F_CONTAINER=1\n" +
                "export G4F_WEBVIEW_DEVTOOLS_SOCKET=webview_devtools_remote_"
                        + android.os.Process.myPid() + "\n" +
                "export G4F_VNC_PORT=" + catalog.vncPort + "\n" +
                "export G4F_NOVNC_DIR=/usr/share/novnc\n" +
                "export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt\n" +
                "export REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt\n" +
                "export CURL_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt\n" +
                "export GIT_SSL_CAINFO=/etc/ssl/certs/ca-certificates.crt\n" +
                "export NODE_EXTRA_CA_CERTS=/etc/ssl/certs/ca-certificates.crt\n" +
                "export G4F_MOBILE_MCP=1\n" +
                "export G4F_MOBILE_MCP_URL=" + MobileMcpServer.ENDPOINT + "\n" +
                refreshDependenciesShell() + "\n" +
                "exec /g4f-bin/g4f-go api --bind 127.0.0.1:" +
                catalog.apiPort + " --debug --no-reload\n");
        chmod(launcher, 0755);
    }

    /** Install the shared Xvnc/XFCE/D-Bus launcher from the APK asset. */
    private void writeDesktopLauncher() throws IOException {
        File bin = new File(rootfs, "usr/local/bin");
        bin.mkdirs();
        // Keep this in sync with provision-desktop.sh by shipping one script;
        // writeLaunchers() also runs after desktop overlays and on reconnect.
        copyAssetFile("container/scripts/g4f-desktop", new File(bin, "g4f-desktop"));
    }

    /** A login bash resets PATH from /etc/profile, so re-add /g4f-bin there. */
    private void writeShellProfile() throws IOException {
        File profileDir = new File(rootfs, "etc/profile.d");
        profileDir.mkdirs();
        writeFile(new File(profileDir, "g4f.sh"),
                "export G4F_CONTAINER=1\n" +
                "export G4F_WEBVIEW_DEVTOOLS_SOCKET=webview_devtools_remote_"
                        + android.os.Process.myPid() + "\n" +
                "export G4F_MOBILE_MCP=1\n" +
                "export G4F_MOBILE_MCP_URL=" + MobileMcpServer.ENDPOINT + "\n" +
                // Shell sessions inherit this profile; clear any Python root
                // left by a host/tool launcher. g4f-go manages its own runtime.
                "unset PYTHONHOME G4F_PYTHON VIRTUAL_ENV PYTHONPATH\n" +
                "export PATH=/g4f-bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin\n");
    }

    private static String hex(byte[] bytes) {
        StringBuilder sb = new StringBuilder(bytes.length * 2);
        for (byte value : bytes) {
            sb.append(String.format("%02x", value & 0xff));
        }
        return sb.toString();
    }

    private void extractDeb(File deb, File destination) throws IOException {
        try (InputStream fileIn = new FileInputStream(deb);
             ArArchiveInputStream ar = new ArArchiveInputStream(fileIn)) {
            ArArchiveEntry entry;
            while ((entry = ar.getNextArEntry()) != null) {
                String name = entry.getName();
                if (!name.startsWith("data.tar")) {
                    continue;
                }
                InputStream tarInput = ar;
                InputStream compressor = null;
                try {
                    if (name.endsWith(".xz")) {
                        compressor = new XZCompressorInputStream(ar);
                    } else if (name.endsWith(".gz")) {
                        compressor = new GzipCompressorInputStream(ar);
                    }
                    tarInput = compressor != null ? compressor : ar;
                    extractTar(tarInput, destination, TERMUX_PREFIX);
                } finally {
                    if (compressor != null) compressor.close();
                }
                return;
            }
        }
        throw new IOException("No data.tar member in " + deb.getName());
    }

    private void extractTarGz(File archive, File destination, String stripPrefix) throws IOException {
        try (InputStream fileIn = new FileInputStream(archive);
             GzipCompressorInputStream gzip = new GzipCompressorInputStream(fileIn)) {
            extractTar(gzip, destination, stripPrefix);
        }
    }

    private void extractTar(InputStream in, File destination, String stripPrefix) throws IOException {
        File destinationRoot = destination.getCanonicalFile();
        try (TarArchiveInputStream tar = new TarArchiveInputStream(in)) {
            TarArchiveEntry entry;
            while ((entry = tar.getNextTarEntry()) != null) {
                String name = normalizeEntryName(entry.getName(), stripPrefix);
                if (name == null || name.isEmpty()) {
                    // Root entries such as "./" are directory markers only.
                    continue;
                }
                if (!isSafeRelativePath(name)) {
                    // A single odd entry in a Debian package must not abort the
                    // whole install. Keep the container safe by skipping it and
                    // make the skip visible in the install progress/log.
                    Log.w("g4f-container", "Skipping unsafe tar entry: " + entry.getName());
                    continue;
                }
                final File target;
                try {
                    target = resolveSafeChild(destinationRoot, name);
                } catch (IOException e) {
                    Log.w("g4f-container", "Skipping path-escaping tar entry: " + entry.getName());
                    continue;
                }
                if (entry.isDirectory()) {
                    // Keep a symlink-to-directory (bin -> usr/bin): deleting
                    // it would replace the link with an empty real directory.
                    // resolveSafeChild canonicalized the parent inside the
                    // rootfs, so mkdirs() cannot escape through it either.
                    if (!isSymbolicLink(target)) {
                        target.delete();
                        target.mkdirs();
                        chmod(target, entry.getMode());
                    }
                } else if (entry.isSymbolicLink()) {
                    // Debian images use absolute links like /bin/more. On Android
                    // those would escape the rootfs, so store them as equivalent
                    // relative links inside the extracted tree.
                    String link = relativeLink(name, entry.getLinkName());
                    if (link == null) {
                        Log.w("g4f-container", "Skipping symlink " + name
                                + " -> " + entry.getLinkName());
                        continue;
                    }
                    target.getParentFile().mkdirs();
                    target.delete();
                    try {
                        Os.symlink(link, target.getAbsolutePath());
                    } catch (Exception ignored) {
                        // Some Android filesystems do not allow symlinks; skip.
                    }
                } else if (entry.isLink()) {
                    String linkName = normalizeEntryName(entry.getLinkName(), stripPrefix);
                    if (!isSafeRelativePath(linkName)) continue;
                    target.getParentFile().mkdirs();
                    target.delete();
                    final File linkTarget;
                    try {
                        linkTarget = resolveSafeChild(destinationRoot, linkName);
                    } catch (IOException e) {
                        Log.w("g4f-container", "Skipping path-escaping hardlink target: " + entry.getLinkName());
                        continue;
                    }
                    // link(2) on a symlink hard-links the link itself, whose
                    // relative target may not resolve from this directory;
                    // copy through it instead.
                    if (isSymbolicLink(linkTarget)) {
                        copyFile(linkTarget, target);
                    } else {
                        try {
                            Os.link(linkTarget.getAbsolutePath(), target.getAbsolutePath());
                        } catch (Exception ignored) {
                            copyFile(linkTarget, target);
                        }
                    }
                } else if (entry.isFile()) {
                    target.getParentFile().mkdirs();
                    // Overwrite stale symlinks instead of writing through them.
                    target.delete();
                    try (OutputStream out = new FileOutputStream(target)) {
                        byte[] buffer = new byte[32 * 1024];
                        int count;
                        while ((count = tar.read(buffer)) != -1) {
                            out.write(buffer, 0, count);
                        }
                    }
                    chmod(target, entry.getMode());
                }
            }
        }
    }

    private static String normalizeEntryName(String raw, String stripPrefix) {
        if (raw == null) return null;
        String name = raw;
        while (name.startsWith("./")) name = name.substring(2);
        if (!stripPrefix.isEmpty() && name.startsWith(stripPrefix)) {
            name = name.substring(stripPrefix.length());
        }
        return name;
    }

    private static boolean isSafeRelativePath(String name) {
        // Android uses '/' as the only path separator. Debian packages contain
        // legitimate escaped names such as system-systemd\x2dcryptsetup.slice,
        // so a backslash is data here, not a traversal. Reject absolute paths
        // and '..' segments instead.
        if (name == null || name.isEmpty() || name.startsWith("/")) {
            return false;
        }
        for (String part : name.split("/")) {
            if (part.equals("..")) return false;
        }
        return true;
    }

    private static File resolveSafeChild(File destinationRoot, String relativeName) throws IOException {
        // Canonicalize only the parent, never the final component. The
        // overlays overlap (base and desktop both ship libbrotli1, gnutls,
        // ...): canonicalizing an existing symlink entry such as
        // libbrotlidec.so.1 resolved through it to libbrotlidec.so.1.0.9,
        // the extractor then deleted that real file and recreated the link
        // on top of it as a self-loop, and the following file entry was
        // skipped because canonicalizing the loop throws. Xvnc then died
        // with "libbrotlidec.so.1: cannot open shared object file: Error 40"
        // (ELOOP). The parent may still contain in-rootfs symlinks
        // (lib -> usr/lib); its canonical form must stay inside the root.
        File lexical = new File(destinationRoot, relativeName);
        File parent = lexical.getParentFile();
        File canonicalParent = parent == null
                ? destinationRoot : parent.getCanonicalFile();
        // File.toPath() is API 26+; minSdk is 24.
        String rootPath = destinationRoot.getPath();
        String parentPath = canonicalParent.getPath();
        if (!parentPath.equals(rootPath)
                && !parentPath.startsWith(rootPath + File.separator)) {
            throw new IOException("Archive entry escapes destination: " + relativeName);
        }
        return new File(canonicalParent, lexical.getName());
    }

    /** Split a path into safe segments, resolving "." and ".." lexically. */
    private static List<String> pathSegments(String path) {
        List<String> segments = new ArrayList<>();
        for (String part : path.split("/")) {
            if (part.isEmpty() || part.equals(".")) continue;
            if (part.equals("..")) {
                if (segments.isEmpty()) return null;
                segments.remove(segments.size() - 1);
            } else {
                segments.add(part);
            }
        }
        return segments;
    }

    /** Make a symlink target relative to the link's directory, inside the rootfs. */
    private static String relativeLink(String name, String linkTarget) {
        List<String> linkPath = pathSegments(name);
        if (linkPath == null || linkPath.isEmpty() || linkTarget == null) {
            return null;
        }
        List<String> linkDir = new ArrayList<>(linkPath.subList(0, linkPath.size() - 1));
        // Resolve a relative target together with the link's directory: on its
        // own, "../lib/x" looks like an escape, and all those links were lost
        // (on x86_64 also usr/lib64/ld-linux-x86-64.so.2, so nothing started).
        List<String> target = pathSegments(linkTarget.startsWith("/")
                ? linkTarget : name + "/../" + linkTarget);
        if (target == null || target.isEmpty()) return null;
        int common = 0;
        while (common < linkDir.size() && common < target.size()
                && linkDir.get(common).equals(target.get(common))) {
            common++;
        }
        List<String> result = new ArrayList<>();
        for (int i = common; i < linkDir.size(); i++) result.add("..");
        result.addAll(target.subList(common, target.size()));
        // String.join is API 26+; minSdk is 24.
        StringBuilder joined = new StringBuilder();
        for (String part : result) {
            if (joined.length() > 0) joined.append('/');
            joined.append(part);
        }
        return joined.toString();
    }

    private static void chmod(File file, int mode) {
        try {
            Os.chmod(file.getAbsolutePath(), mode & 0777);
        } catch (Exception ignored) {
            // Fall back to java.io permissions on filesystems without chmod.
            if (file.isFile()) file.setExecutable((mode & 0111) != 0, false);
        }
    }

    private static void copyFile(File from, File to) throws IOException {
        if (!from.exists()) return;
        try (InputStream in = new FileInputStream(from);
             OutputStream out = new FileOutputStream(to)) {
            byte[] buffer = new byte[32 * 1024];
            int count;
            while ((count = in.read(buffer)) != -1) out.write(buffer, 0, count);
        }
    }

    /** Copy one APK asset file into the rootfs and make it executable. */
    private void copyAssetFile(String assetPath, File target) throws IOException {
        target.getParentFile().mkdirs();
        try (InputStream in = context.getAssets().open(assetPath);
             OutputStream out = new FileOutputStream(target)) {
            byte[] buffer = new byte[8192];
            int count;
            while ((count = in.read(buffer)) != -1) out.write(buffer, 0, count);
        }
        chmod(target, 0755);
    }

    /** Copy the contents of an APK asset directory into a filesystem directory. */
    private void copyAssetTree(String assetPath, File targetDir) throws IOException {
        // An older APK may have left a file where this one ships a directory
        // (or the reverse below); replace it instead of failing the install.
        if (targetDir.isFile()) targetDir.delete();
        targetDir.mkdirs();
        String[] children = context.getAssets().list(assetPath);
        if (children == null) {
            return;
        }
        for (String child : children) {
            String childPath = assetPath + "/" + child;
            String[] grandchildren = context.getAssets().list(childPath);
            if (grandchildren == null || grandchildren.length == 0) {
                File target = new File(targetDir, child);
                if (target.isDirectory()) deleteRecursively(target);
                target.getParentFile().mkdirs();
                try (InputStream in = context.getAssets().open(childPath);
                     OutputStream out = new FileOutputStream(target)) {
                    byte[] buffer = new byte[8192];
                    int count;
                    while ((count = in.read(buffer)) != -1) out.write(buffer, 0, count);
                }
                chmod(target, 0755);
            } else {
                copyAssetTree(childPath, new File(targetDir, child));
            }
        }
    }

    private static void writeFile(File file, String content) throws IOException {
        file.getParentFile().mkdirs();
        // Rootfs images may ship /etc/resolv.conf as a dangling symlink.
        file.delete();
        try (OutputStream out = new FileOutputStream(file)) {
            out.write(content.getBytes(StandardCharsets.UTF_8));
        }
    }

    /** API-24-safe symlink test (java.nio.file.Files needs API 26). */
    private static boolean isSymbolicLink(File file) {
        try {
            return (Os.lstat(file.getAbsolutePath()).st_mode & 0170000) == 0120000;
        } catch (Exception e) {
            return false;
        }
    }

    private static void deleteRecursively(File file) {
        if (file == null) return;
        // Never follow symlinks: the rootfs is full of them (bin -> usr/bin,
        // links into /sdcard or back to an ancestor). Following one could
        // delete outside the container or recurse forever, which made a
        // reinstall after an update fail until the data was cleared.
        if (isSymbolicLink(file)) {
            file.delete();
            return;
        }
        if (!file.exists()) return;
        File[] children = file.listFiles();
        if (children != null) {
            for (File child : children) deleteRecursively(child);
        }
        file.delete();
    }
}
