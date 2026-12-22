package dev.g4f.android;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.PackageInfo;
import android.content.pm.PackageManager;
import android.content.pm.Signature;
import android.net.Uri;
import android.os.Build;
import android.provider.Settings;
import android.util.Log;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.TextView;
import android.widget.Toast;

import androidx.core.content.FileProvider;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.HashSet;
import java.util.Locale;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Self-update for the sideloaded (GitHub Releases) build of the app.
 *
 * <p>On launch the app checks at most once a day whether a newer GitHub
 * release exists. If one does, the user is offered the update; the APK is
 * downloaded into the app cache, verified (same package name, higher
 * versionCode, same signing certificate as the installed app) and handed to
 * the system package installer. Nothing is installed silently: Android
 * always shows its own confirmation, and on Android 8+ the user first has to
 * allow this app to install packages.
 *
 * <p>The check deliberately avoids the GitHub REST API in the common case:
 * {@code /releases/latest} redirects to {@code /releases/tag/<tag>}, and the
 * release workflow publishes the container APK as {@code g4f-<tag>.apk}
 * (the Tauri app is {@code g4f-app-<tag>.apk} and must not be picked). The
 * API is only used as a fallback when the newest release has no such asset
 * (which happens), because unauthenticated API calls are rate-limited per IP.
 *
 * <p>Play Store installs are left to Play, and local builds (the
 * {@code 999999} versionCode sentinel from {@code app/build.gradle}) cannot
 * self-update because a release APK would be a downgrade signed with a
 * different key.
 */
public final class AppUpdater {

    private static final String TAG = "g4f-updater";
    private static final String PREFS = "app_updater";
    private static final String KEY_LAST_CHECK_MS = "last_check_ms";
    private static final String KEY_SKIPPED_VERSION = "skipped_version";
    private static final String KEY_PENDING_APK = "pending_apk";

    private static final String LATEST_RELEASE_URL =
            "https://github.com/xtekky/gpt4free/releases/latest";
    private static final String RELEASE_DOWNLOAD_BASE =
            "https://github.com/xtekky/gpt4free/releases/download/";
    private static final String RELEASES_API_URL =
            "https://api.github.com/repos/xtekky/gpt4free/releases?per_page=10";

    /** Automatic checks run at most this often; manual checks ignore it. */
    private static final long CHECK_INTERVAL_MS = 24L * 60L * 60L * 1000L;
    /** versionCode of local builds without a version property (build.gradle). */
    private static final long LOCAL_BUILD_VERSION_CODE = 999999L;

    private static final Pattern TAG_PATTERN =
            Pattern.compile("^v?(\\d+)\\.(\\d+)\\.(\\d+)(?:[-+].*)?$");
    // g4f-<tag>.apk, or g4f-<tag>-no-container.apk for the build without
    // the container: each build updates to its own variant.
    private static final Pattern APK_ASSET_PATTERN =
            Pattern.compile("^g4f-(v?\\d+\\.\\d+\\.\\d+)"
                    + Pattern.quote(BuildConfig.APK_SUFFIX) + "\\.apk$");

    private static final ExecutorService EXECUTOR = Executors.newSingleThreadExecutor(runnable -> {
        Thread thread = new Thread(runnable, "g4f-updater");
        thread.setDaemon(true);
        return thread;
    });
    private static final AtomicBoolean BUSY = new AtomicBoolean(false);

    private AppUpdater() {
    }

    /** Throttled, silent check meant to be called from the launcher activity. */
    public static void checkOnLaunch(Activity activity) {
        SharedPreferences prefs = prefs(activity);
        long lastCheck = prefs.getLong(KEY_LAST_CHECK_MS, 0L);
        if (System.currentTimeMillis() - lastCheck < CHECK_INTERVAL_MS) {
            return;
        }
        check(activity, false);
    }

    /** Unthrottled check with user feedback, for an explicit "Update" button. */
    public static void checkManually(Activity activity) {
        check(activity, true);
    }

    /**
     * Resume a verified download after the user returns from the
     * "install unknown apps" settings screen. Call from {@code onResume}.
     */
    public static void onResume(Activity activity) {
        SharedPreferences prefs = prefs(activity);
        String pendingPath = prefs.getString(KEY_PENDING_APK, null);
        if (pendingPath == null) {
            return;
        }
        File apk = new File(pendingPath);
        if (!apk.isFile()) {
            prefs.edit().remove(KEY_PENDING_APK).apply();
            return;
        }
        if (canInstallPackages(activity)) {
            prefs.edit().remove(KEY_PENDING_APK).apply();
            launchInstaller(activity, apk);
        }
        // Permission still missing: keep the pending APK so a later grant
        // followed by returning to the app picks it up.
    }

    // ── Check ────────────────────────────────────────────────────────────

    private static void check(Activity activity, boolean manual) {
        String blocker = selfUpdateBlocker(activity);
        if (blocker != null) {
            if (manual) {
                showMessage(activity, "Updates", blocker);
            } else {
                Log.i(TAG, "Skipping update check: " + blocker);
            }
            return;
        }
        if (!BUSY.compareAndSet(false, true)) {
            if (manual) {
                toast(activity, "An update check is already running");
            }
            return;
        }
        if (manual) {
            toast(activity, "Checking for updates…");
        }
        // Record the attempt up front so a failing network does not turn
        // every launch into a retry; manual checks bypass the throttle.
        prefs(activity).edit()
                .putLong(KEY_LAST_CHECK_MS, System.currentTimeMillis())
                .apply();

        String currentVersion = currentVersionName(activity);
        EXECUTOR.execute(() -> {
            try {
                Update update = findUpdate(currentVersion);
                activity.runOnUiThread(() -> {
                    BUSY.set(false);
                    if (!isUsable(activity)) {
                        return;
                    }
                    if (update == null) {
                        if (manual) {
                            showMessage(activity, "Updates",
                                    "G4F " + currentVersion + " is up to date.");
                        }
                        return;
                    }
                    if (!manual && update.version.equals(
                            prefs(activity).getString(KEY_SKIPPED_VERSION, null))) {
                        Log.i(TAG, "Update " + update.version + " was skipped by the user");
                        return;
                    }
                    showUpdateDialog(activity, currentVersion, update);
                });
            } catch (Exception error) {
                Log.w(TAG, "Update check failed", error);
                activity.runOnUiThread(() -> {
                    BUSY.set(false);
                    if (manual && isUsable(activity)) {
                        showMessage(activity, "Update check failed",
                                "Could not check for updates. Check your connection "
                                        + "and try again.\n\n" + error.getMessage());
                    }
                });
            }
        });
    }

    /** Why self-update cannot work for this install, or {@code null} if it can. */
    private static String selfUpdateBlocker(Activity activity) {
        if (isPlayStoreInstall(activity)) {
            return "This copy of G4F was installed from Google Play, "
                    + "so updates are delivered by the Play Store.";
        }
        if (currentVersionCode(activity) >= LOCAL_BUILD_VERSION_CODE) {
            return "This is a local build, which cannot update itself to a "
                    + "release APK (different signing key, lower versionCode). "
                    + "Install the release APK once, then self-update works.";
        }
        return null;
    }

    private static boolean isPlayStoreInstall(Activity activity) {
        try {
            String installer;
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                installer = activity.getPackageManager()
                        .getInstallSourceInfo(activity.getPackageName())
                        .getInstallingPackageName();
            } else {
                @SuppressWarnings("deprecation")
                String legacyInstaller = activity.getPackageManager()
                        .getInstallerPackageName(activity.getPackageName());
                installer = legacyInstaller;
            }
            return "com.android.vending".equals(installer);
        } catch (Exception error) {
            return false;
        }
    }

    /**
     * Find a release newer than {@code currentVersion} that ships the
     * container APK, or {@code null} when already up to date.
     */
    private static Update findUpdate(String currentVersion) throws IOException {
        String latestTag = latestReleaseTag();
        if (latestTag != null && compareVersions(latestTag, currentVersion) > 0) {
            String assetName = "g4f-" + latestTag + BuildConfig.APK_SUFFIX + ".apk";
            String url = RELEASE_DOWNLOAD_BASE + latestTag + "/" + assetName;
            long size = remoteSize(url);
            if (size >= 0) {
                return new Update(normalizeVersion(latestTag), assetName, url, size);
            }
            Log.i(TAG, "Latest release " + latestTag + " has no " + assetName
                    + "; falling back to the releases API");
        } else if (latestTag != null) {
            return null;
        }
        return findUpdateViaApi(currentVersion);
    }

    /** Tag of the newest release, from the /releases/latest redirect. */
    private static String latestReleaseTag() {
        HttpURLConnection connection = null;
        try {
            connection = open(LATEST_RELEASE_URL);
            connection.setInstanceFollowRedirects(false);
            connection.setRequestMethod("GET");
            int code = connection.getResponseCode();
            String location = connection.getHeaderField("Location");
            if ((code == 301 || code == 302 || code == 307 || code == 308)
                    && location != null) {
                String tag = location.substring(location.lastIndexOf('/') + 1);
                return TAG_PATTERN.matcher(tag).matches() ? tag : null;
            }
            Log.w(TAG, "Unexpected /releases/latest response: HTTP " + code);
            return null;
        } catch (IOException error) {
            Log.w(TAG, "Could not resolve latest release", error);
            return null;
        } finally {
            if (connection != null) {
                connection.disconnect();
            }
        }
    }

    /** Content length of {@code url}, or -1 when it does not exist. */
    private static long remoteSize(String url) {
        HttpURLConnection connection = null;
        try {
            connection = open(url);
            connection.setRequestMethod("HEAD");
            if (connection.getResponseCode() != HttpURLConnection.HTTP_OK) {
                return -1;
            }
            return Math.max(0L, connection.getContentLengthLong());
        } catch (IOException error) {
            return -1;
        } finally {
            if (connection != null) {
                connection.disconnect();
            }
        }
    }

    /**
     * Fallback: scan recent releases for the newest one shipping
     * {@code g4f-<version>.apk}. Needed when the newest release has no APK.
     */
    private static Update findUpdateViaApi(String currentVersion) throws IOException {
        HttpURLConnection connection = open(RELEASES_API_URL);
        connection.setRequestProperty("Accept", "application/vnd.github+json");
        try {
            int code = connection.getResponseCode();
            if (code != HttpURLConnection.HTTP_OK) {
                throw new IOException("GitHub API returned HTTP " + code);
            }
            String body = readFully(connection.getInputStream());
            JSONArray releases = new JSONArray(body);
            Update best = null;
            for (int i = 0; i < releases.length(); i++) {
                JSONObject release = releases.getJSONObject(i);
                if (release.optBoolean("draft") || release.optBoolean("prerelease")) {
                    continue;
                }
                JSONArray assets = release.optJSONArray("assets");
                if (assets == null) {
                    continue;
                }
                for (int j = 0; j < assets.length(); j++) {
                    JSONObject asset = assets.getJSONObject(j);
                    String name = asset.optString("name");
                    Matcher matcher = APK_ASSET_PATTERN.matcher(name);
                    if (!matcher.matches()) {
                        continue;
                    }
                    String version = normalizeVersion(matcher.group(1));
                    String url = asset.optString("browser_download_url");
                    if (compareVersions(version, currentVersion) <= 0
                            || !isGitHubDownloadUrl(url)) {
                        continue;
                    }
                    if (best == null || compareVersions(version, best.version) > 0) {
                        best = new Update(version, name, url, asset.optLong("size", 0L));
                    }
                }
            }
            return best;
        } catch (org.json.JSONException error) {
            throw new IOException("Unexpected response from the GitHub API", error);
        } finally {
            connection.disconnect();
        }
    }

    private static boolean isGitHubDownloadUrl(String url) {
        return url != null && url.startsWith(RELEASE_DOWNLOAD_BASE);
    }

    // ── Download & install ───────────────────────────────────────────────

    private static void showUpdateDialog(Activity activity, String currentVersion, Update update) {
        StringBuilder message = new StringBuilder()
                .append("G4F ").append(update.version).append(" is available ")
                .append("(you have ").append(currentVersion).append(").");
        if (update.sizeBytes > 0) {
            message.append("\n\nDownload size: ")
                    .append(String.format(Locale.US, "%.1f MB", update.sizeBytes / 1_000_000.0));
        }
        message.append("\n\nThe APK is downloaded from GitHub Releases and "
                + "verified against this app's signing key before installing.");
        new AlertDialog.Builder(activity)
                .setTitle("Update available")
                .setMessage(message.toString())
                .setPositiveButton("Update now", (dialog, which) -> download(activity, update))
                .setNegativeButton("Later", null)
                .setNeutralButton("Skip this version", (dialog, which) ->
                        prefs(activity).edit()
                                .putString(KEY_SKIPPED_VERSION, update.version)
                                .apply())
                .show();
    }

    private static void download(Activity activity, Update update) {
        if (!BUSY.compareAndSet(false, true)) {
            toast(activity, "An update is already in progress");
            return;
        }
        AtomicBoolean cancelled = new AtomicBoolean(false);

        ProgressBar progressBar = new ProgressBar(
                activity, null, android.R.attr.progressBarStyleHorizontal);
        progressBar.setMax(100);
        progressBar.setIndeterminate(update.sizeBytes <= 0);
        TextView progressText = new TextView(activity);
        progressText.setText("Downloading " + update.assetName + "…");
        LinearLayout layout = new LinearLayout(activity);
        layout.setOrientation(LinearLayout.VERTICAL);
        int padding = (int) (20 * activity.getResources().getDisplayMetrics().density);
        layout.setPadding(padding, padding / 2, padding, 0);
        layout.addView(progressText);
        layout.addView(progressBar);

        AlertDialog dialog = new AlertDialog.Builder(activity)
                .setTitle("Downloading update")
                .setView(layout)
                .setCancelable(false)
                .setNegativeButton("Cancel", (d, which) -> cancelled.set(true))
                .create();
        dialog.show();

        EXECUTOR.execute(() -> {
            File apk = null;
            try {
                apk = downloadApk(activity, update, cancelled, percent ->
                        activity.runOnUiThread(() -> {
                            if (percent >= 0) {
                                progressBar.setIndeterminate(false);
                                progressBar.setProgress(percent);
                                progressText.setText("Downloading " + update.assetName
                                        + "… " + percent + "%");
                            }
                        }));
                verifyApk(activity, apk);
                File verifiedApk = apk;
                activity.runOnUiThread(() -> {
                    BUSY.set(false);
                    dialog.dismiss();
                    if (isUsable(activity)) {
                        install(activity, verifiedApk);
                    }
                });
            } catch (Exception error) {
                if (apk != null) {
                    //noinspection ResultOfMethodCallIgnored
                    apk.delete();
                }
                boolean wasCancelled = cancelled.get();
                if (!wasCancelled) {
                    Log.w(TAG, "Update download failed", error);
                }
                activity.runOnUiThread(() -> {
                    BUSY.set(false);
                    dialog.dismiss();
                    if (!wasCancelled && isUsable(activity)) {
                        showMessage(activity, "Update failed",
                                error.getMessage() != null
                                        ? error.getMessage()
                                        : "The update could not be downloaded.");
                    }
                });
            }
        });
    }

    private interface ProgressListener {
        void onProgress(int percent);
    }

    private static File downloadApk(Activity activity, Update update,
                                    AtomicBoolean cancelled,
                                    ProgressListener listener) throws IOException {
        File dir = new File(activity.getCacheDir(), "updates");
        if (!dir.isDirectory() && !dir.mkdirs()) {
            throw new IOException("Could not create the update download folder.");
        }
        // Drop APKs from earlier attempts so the cache does not grow.
        File[] stale = dir.listFiles();
        if (stale != null) {
            for (File file : stale) {
                //noinspection ResultOfMethodCallIgnored
                file.delete();
            }
        }
        File target = new File(dir, update.assetName);
        File partial = new File(dir, update.assetName + ".part");

        HttpURLConnection connection = open(update.url);
        connection.setReadTimeout(60_000);
        try {
            int code = connection.getResponseCode();
            if (code != HttpURLConnection.HTTP_OK) {
                throw new IOException("Download failed: HTTP " + code);
            }
            long total = connection.getContentLengthLong();
            if (total <= 0) {
                total = update.sizeBytes;
            }
            long downloaded = 0L;
            int lastPercent = -1;
            try (InputStream in = connection.getInputStream();
                 OutputStream out = new FileOutputStream(partial)) {
                byte[] buffer = new byte[64 * 1024];
                int read;
                while ((read = in.read(buffer)) != -1) {
                    if (cancelled.get()) {
                        throw new IOException("Download cancelled.");
                    }
                    out.write(buffer, 0, read);
                    downloaded += read;
                    if (total > 0) {
                        int percent = (int) Math.min(100L, downloaded * 100L / total);
                        if (percent != lastPercent) {
                            lastPercent = percent;
                            listener.onProgress(percent);
                        }
                    }
                }
            }
            if (downloaded == 0L || (total > 0 && downloaded != total)) {
                throw new IOException("Download was incomplete ("
                        + downloaded + " of " + total + " bytes).");
            }
        } finally {
            connection.disconnect();
        }
        if (!partial.renameTo(target)) {
            throw new IOException("Could not finish the downloaded update file.");
        }
        return target;
    }

    /**
     * Refuse anything that is not a newer build of this exact app signed
     * with the same key. Android would reject a mismatched signature anyway,
     * but failing here gives a clear message instead of "App not installed".
     */
    @SuppressWarnings("deprecation") // GET_SIGNATURES is the pre-Android 9 path
    private static void verifyApk(Activity activity, File apk) throws IOException {
        PackageManager pm = activity.getPackageManager();
        int flags = Build.VERSION.SDK_INT >= Build.VERSION_CODES.P
                ? PackageManager.GET_SIGNING_CERTIFICATES
                : PackageManager.GET_SIGNATURES;
        PackageInfo archive = pm.getPackageArchiveInfo(apk.getAbsolutePath(), flags);
        if (archive == null) {
            throw new IOException("The downloaded file is not a valid APK.");
        }
        if (!activity.getPackageName().equals(archive.packageName)) {
            throw new IOException("The downloaded APK is a different app ("
                    + archive.packageName + "); not installing it.");
        }
        long archiveVersionCode = versionCodeOf(archive);
        if (archiveVersionCode <= currentVersionCode(activity)) {
            throw new IOException("The downloaded APK (versionCode "
                    + archiveVersionCode + ") is not newer than the installed app.");
        }
        PackageInfo installed;
        try {
            installed = pm.getPackageInfo(activity.getPackageName(), flags);
        } catch (PackageManager.NameNotFoundException error) {
            throw new IOException("Could not read the installed app's signature.", error);
        }
        Set<String> archiveSigners = signerDigests(archive);
        Set<String> installedSigners = signerDigests(installed);
        if (archiveSigners.isEmpty() || !archiveSigners.equals(installedSigners)) {
            throw new IOException("The downloaded APK is signed with a different "
                    + "key than the installed app, so Android cannot update in "
                    + "place. Uninstall G4F once, then install the release APK.");
        }
    }

    private static Set<String> signerDigests(PackageInfo info) throws IOException {
        Signature[] signatures;
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P
                && info.signingInfo != null) {
            signatures = info.signingInfo.getApkContentsSigners();
        } else {
            @SuppressWarnings("deprecation")
            Signature[] legacy = info.signatures;
            signatures = legacy;
        }
        Set<String> digests = new HashSet<>();
        if (signatures == null) {
            return digests;
        }
        try {
            MessageDigest digest = MessageDigest.getInstance("SHA-256");
            for (Signature signature : signatures) {
                byte[] hash = digest.digest(signature.toByteArray());
                StringBuilder hex = new StringBuilder(hash.length * 2);
                for (byte b : hash) {
                    hex.append(String.format(Locale.US, "%02x", b));
                }
                digests.add(hex.toString());
            }
        } catch (java.security.NoSuchAlgorithmException error) {
            throw new IOException("SHA-256 is not available on this device.", error);
        }
        return digests;
    }

    private static void install(Activity activity, File apk) {
        if (!canInstallPackages(activity)) {
            prefs(activity).edit()
                    .putString(KEY_PENDING_APK, apk.getAbsolutePath())
                    .apply();
            new AlertDialog.Builder(activity)
                    .setTitle("Allow installs from G4F")
                    .setMessage("Android needs your permission before G4F can "
                            + "install its own update. Enable \"Allow from this "
                            + "source\" for G4F, then come back — the update is "
                            + "already downloaded and verified.")
                    .setPositiveButton("Open settings", (dialog, which) -> {
                        Intent intent = new Intent(
                                Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES,
                                Uri.parse("package:" + activity.getPackageName()));
                        try {
                            activity.startActivity(intent);
                        } catch (Exception error) {
                            toast(activity, "Could not open the settings screen");
                        }
                    })
                    .setNegativeButton("Cancel", (dialog, which) ->
                            prefs(activity).edit().remove(KEY_PENDING_APK).apply())
                    .show();
            return;
        }
        launchInstaller(activity, apk);
    }

    private static boolean canInstallPackages(Activity activity) {
        return Build.VERSION.SDK_INT < Build.VERSION_CODES.O
                || activity.getPackageManager().canRequestPackageInstalls();
    }

    private static void launchInstaller(Activity activity, File apk) {
        Uri uri = FileProvider.getUriForFile(
                activity, activity.getPackageName() + ".fileprovider", apk);
        Intent intent = new Intent(Intent.ACTION_VIEW)
                .setDataAndType(uri, "application/vnd.android.package-archive")
                .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
        try {
            activity.startActivity(intent);
        } catch (Exception error) {
            Log.w(TAG, "Could not start the package installer", error);
            showMessage(activity, "Update failed",
                    "Could not open the Android package installer.");
        }
    }

    // ── Helpers ──────────────────────────────────────────────────────────

    private static final class Update {
        final String version;
        final String assetName;
        final String url;
        final long sizeBytes;

        Update(String version, String assetName, String url, long sizeBytes) {
            this.version = version;
            this.assetName = assetName;
            this.url = url;
            this.sizeBytes = sizeBytes;
        }
    }

    private static SharedPreferences prefs(Context context) {
        return context.getSharedPreferences(PREFS, Context.MODE_PRIVATE);
    }

    private static boolean isUsable(Activity activity) {
        return !activity.isFinishing() && !activity.isDestroyed();
    }

    private static String currentVersionName(Activity activity) {
        try {
            String versionName = activity.getPackageManager()
                    .getPackageInfo(activity.getPackageName(), 0).versionName;
            return versionName != null ? normalizeVersion(versionName) : "0.0.0";
        } catch (Exception error) {
            return "0.0.0";
        }
    }

    private static long currentVersionCode(Activity activity) {
        try {
            return versionCodeOf(activity.getPackageManager()
                    .getPackageInfo(activity.getPackageName(), 0));
        } catch (Exception error) {
            return 0L;
        }
    }

    private static long versionCodeOf(PackageInfo info) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            return info.getLongVersionCode();
        }
        @SuppressWarnings("deprecation")
        long versionCode = info.versionCode;
        return versionCode;
    }

    private static String normalizeVersion(String version) {
        return version != null && version.startsWith("v")
                ? version.substring(1)
                : version;
    }

    /** Compare the numeric core of two versions ("v9.2.4" vs "9.2.3"). */
    static int compareVersions(String left, String right) {
        int[] a = parseVersion(left);
        int[] b = parseVersion(right);
        for (int i = 0; i < 3; i++) {
            if (a[i] != b[i]) {
                return Integer.compare(a[i], b[i]);
            }
        }
        return 0;
    }

    private static int[] parseVersion(String version) {
        int[] parts = new int[3];
        if (version == null) {
            return parts;
        }
        Matcher matcher = TAG_PATTERN.matcher(version.trim());
        if (matcher.matches()) {
            for (int i = 0; i < 3; i++) {
                parts[i] = Integer.parseInt(matcher.group(i + 1));
            }
        }
        return parts;
    }

    private static HttpURLConnection open(String url) throws IOException {
        HttpURLConnection connection = (HttpURLConnection) new URL(url).openConnection();
        connection.setConnectTimeout(15_000);
        connection.setReadTimeout(30_000);
        connection.setRequestProperty("User-Agent", "G4F-Android-Updater");
        return connection;
    }

    private static String readFully(InputStream in) throws IOException {
        StringBuilder body = new StringBuilder();
        try (BufferedReader reader = new BufferedReader(
                new InputStreamReader(in, StandardCharsets.UTF_8))) {
            String line;
            while ((line = reader.readLine()) != null) {
                body.append(line);
            }
        }
        return body.toString();
    }

    private static void showMessage(Activity activity, String title, String message) {
        new AlertDialog.Builder(activity)
                .setTitle(title)
                .setMessage(message)
                .setPositiveButton("OK", null)
                .show();
    }

    private static void toast(Activity activity, String message) {
        Toast.makeText(activity, message, Toast.LENGTH_SHORT).show();
    }
}
