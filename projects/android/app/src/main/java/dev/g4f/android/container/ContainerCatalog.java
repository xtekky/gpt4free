package dev.g4f.android.container;

import android.content.Context;
import android.os.Build;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/** Parsed view of assets/container/catalog.json. */
public final class ContainerCatalog {

    public static final class Asset {
        public final String url;
        public final String sha256;
        public final long bytes;

        Asset(String url, String sha256, long bytes) {
            this.url = url;
            this.sha256 = sha256;
            this.bytes = bytes;
        }
    }

    public final String distributionName;
    public final Asset rootfs;
    public final Asset proot;
    public final Asset libtalloc;
    public final Asset libandroidShmem;
    /** Optional overlay with pre-provisioned launchers already installed. */
    public final Asset prebuilt;
    /** Optional overlay with XFCE, TigerVNC and noVNC already installed. */
    public final Asset desktopPrebuilt;
    public final int apiPort;
    public final int vncPort;
    public final int novncPort;
    public final List<String> basePackages;
    public final List<String> desktopPackages;
    /** Hash of every asset an install extracts, written into the installed
     *  marker. It only records what the container was made from: a different
     *  value after an app update must never invalidate the container, which
     *  holds the user's own files and tools. */
    public final String fingerprint;
    /** Hash of the libraries PRoot itself loads. They live outside the Debian
     *  system, so an app update replaces them without touching it. */
    public final String runtimeFingerprint;

    private ContainerCatalog(JSONObject json) throws JSONException {
        JSONObject distro = json.getJSONObject("distribution");
        distributionName = distro.getString("name");
        String abi = selectAbi(distro.getJSONObject("rootfs"));
        rootfs = parseAsset(distro.getJSONObject("rootfs").getJSONObject(abi));

        JSONObject runtime = json.getJSONObject("runtime");
        proot = parsePackage(runtime.getJSONObject("proot"), abi);
        libtalloc = parsePackage(runtime.getJSONObject("libtalloc"), abi);
        libandroidShmem = parsePackage(runtime.getJSONObject("libandroid-shmem"), abi);

        JSONObject g4f = json.getJSONObject("g4f");
        apiPort = g4f.getInt("api_port");
        vncPort = g4f.getInt("vnc_port");
        novncPort = g4f.getInt("novnc_port");
        // The APK can only carry one ABI's overlay. If a mismatched APK is
        // installed on another ABI, fall back to provisioning instead of
        // extracting an overlay with the wrong CPython binaries.
        String prebuiltAbi = g4f.optString("prebuilt_abi", "");
        prebuilt = (g4f.isNull("prebuilt") || !abiSupported(prebuiltAbi))
                ? null : parseAsset(g4f.getJSONObject("prebuilt"));
        // Built on top of that overlay, so it is useless without it.
        String desktopPrebuiltAbi = g4f.optString("desktop_prebuilt_abi", "");    
        desktopPrebuilt = (prebuilt == null || g4f.isNull("desktop_prebuilt")                || (!desktopPrebuiltAbi.isEmpty() && !abiSupported(desktopPrebuiltAbi)))
                ? null : parseAsset(g4f.getJSONObject("desktop_prebuilt"));
        basePackages = parseList(g4f.getJSONArray("base_packages"));
        desktopPackages = parseList(g4f.getJSONArray("desktop_packages"));
        // Not the desktop overlay (null keeps the hash of older apps): its URL
        // changes with every release, and a container that has the desktop, or
        // does without it, must not be thrown away for that.
        fingerprint = fingerprint(rootfs, proot, libtalloc, libandroidShmem,
                prebuilt, null);
        runtimeFingerprint = fingerprint(libtalloc, libandroidShmem);
    }

    /** Bump when extraction semantics change, to tell containers extracted
     *  by the old code apart. v2: tar extraction
     *  no longer canonicalizes the final path component, which turned
     *  overlapping overlay symlinks (libbrotlidec.so.1, ...) into
     *  self-loops (ELOOP) and broke the desktop. v3: Debian 13 (trixie)
     *  rootfs. */
    private static final String CONTAINER_FORMAT = "container-format-3\n";

    private static String fingerprint(Asset... assets) {
        try {
            MessageDigest digest = MessageDigest.getInstance("SHA-256");
            digest.update(CONTAINER_FORMAT.getBytes(StandardCharsets.UTF_8));
            for (Asset asset : assets) {
                String line = asset == null ? "-\n"
                        : asset.url + " " + asset.sha256 + "\n";
                digest.update(line.getBytes(StandardCharsets.UTF_8));
            }
            StringBuilder hex = new StringBuilder();
            for (byte value : digest.digest()) {
                hex.append(String.format("%02x", value & 0xff));
            }
            return hex.toString();
        } catch (NoSuchAlgorithmException e) {
            // SHA-256 is mandatory on Android; never silently reuse a
            // container whose catalog cannot be fingerprinted.
            throw new IllegalStateException("SHA-256 unavailable", e);
        }
    }

    public static ContainerCatalog load(Context context) throws IOException, JSONException {
        byte[] raw;
        try (InputStream in = context.getAssets().open("container/catalog.json")) {
            ByteArrayOutputStream out = new ByteArrayOutputStream();
            byte[] buffer = new byte[8192];
            int count;
            while ((count = in.read(buffer)) != -1) {
                out.write(buffer, 0, count);
            }
            raw = out.toByteArray();
        }
        return new ContainerCatalog(new JSONObject(new String(raw, StandardCharsets.UTF_8)));
    }

    private static Asset parseAsset(JSONObject json) throws JSONException {
        return new Asset(json.getString("url"), json.getString("sha256"), json.optLong("bytes", 0L));
    }

    private static Asset parsePackage(JSONObject json, String abi) throws JSONException {
        return parseAsset(json.getJSONObject("packages").getJSONObject(abi));
    }

    private static List<String> parseList(JSONArray array) throws JSONException {
        List<String> result = new ArrayList<>();
        for (int i = 0; i < array.length(); i++) {
            result.add(array.getString(i));
        }
        return result;
    }

    private static boolean abiSupported(String abi) {
        if (abi == null || abi.isEmpty()) return true;
        if (Build.SUPPORTED_ABIS == null) return false;
        for (String supported : Build.SUPPORTED_ABIS) {
            if (abi.equals(supported)) return true;
        }
        return false;
    }

    /** Pick the first ABI for which the catalog has every required asset. */
    private static String selectAbi(JSONObject rootfs) throws JSONException {
        List<String> preferred = new ArrayList<>();
        if (Build.SUPPORTED_ABIS != null) {
            preferred.addAll(Arrays.asList(Build.SUPPORTED_ABIS));
        }
        // Only guess when the device reports no ABIs: a 32-bit-only device
        // (armeabi-v7a) cannot run the arm64 rootfs, so it gets none.
        if (preferred.isEmpty()) {
            preferred.add("arm64-v8a");
            preferred.add("x86_64");
        }
        for (String abi : preferred) {
            if (rootfs.has(abi)) {
                return abi;
            }
        }
        throw new JSONException("No supported ABI in rootfs catalog");
    }
}
