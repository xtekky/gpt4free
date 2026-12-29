package dev.g4f.android;

import android.content.Context;
import android.net.LocalSocket;
import android.net.LocalSocketAddress;
import android.util.Log;

import java.io.File;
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
import java.util.Locale;

/**
 * Small on-device model through llama.cpp: the APK ships llama-server as
 * {@code libllama-server.so} (prepare_llama.py). On first use the GGUF model
 * is downloaded into app-private storage and verified; the server then
 * listens on a Unix socket there, so it opens no TCP port. The app's Python
 * server reaches it through the LlamaCpp provider, which calls
 * {@link #ensureRunning()} over Chaquopy's Java bridge.
 */
public final class LocalLlm {
    private static final String TAG = "g4f-local-llm";

    /** Qwen3 0.6B, Q4_K_M (unsloth/Qwen3-0.6B-GGUF), pinned by SHA-256. */
    public static final String MODEL_NAME = "qwen3-0.6b";
    private static final String MODEL_FILE = "Qwen3-0.6B-Q4_K_M.gguf";
    private static final String MODEL_URL =
            "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/" + MODEL_FILE;
    private static final String MODEL_SHA256 =
            "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a";
    public static final long MODEL_BYTES = 396_705_472L;
    private static final int CONTEXT = 4096;
    private static final long START_TIMEOUT_MS = 120_000L;

    private static Context appContext;
    private static Process process;
    private static volatile String status = "idle";
    private static volatile int downloadPercent = -1;

    private LocalLlm() {}

    /** Called once by the Application. */
    public static void init(Context context) {
        appContext = context.getApplicationContext();
    }

    /** True when this APK ships llama-server for the device's ABI. */
    public static boolean isAvailable() {
        return appContext != null && serverBinary().canExecute();
    }

    /** "idle", "downloading", "starting", "ready" or "error: ..." */
    public static String status() {
        return status;
    }

    /** Model download progress, 0-100, or -1 when not downloading. */
    public static int downloadPercent() {
        return downloadPercent;
    }

    /** Bytes of the model (or partial download) on device. */
    public static long downloadedBytes() {
        if (appContext == null) return 0L;
        File model = modelFile();
        if (model.exists()) return model.length();
        File partial = new File(model.getPath() + ".part");
        return partial.exists() ? partial.length() : 0L;
    }

    /** Download the model in the background (no server start). */
    public static String downloadModelAsync() {
        if (isModelDownloaded()) return "ready";
        if (!"downloading".equals(status)) {
            status = "downloading";
            new Thread(() -> {
                try { ensureModel(); status = "idle"; }
                catch (Exception e) { status = "error: " + e.getMessage(); }
            }, "g4f-local-llm-download").start();
        }
        return status;
    }

    /** Delete the downloaded model; stops the server first. */
    public static synchronized boolean deleteModel() {
        stopLocked();
        status = "idle";
        File model = modelFile();
        File partial = new File(model.getPath() + ".part");
        partial.delete();
        return !model.exists() || model.delete();
    }

    /** True when the model file is already downloaded. */
    public static boolean isModelDownloaded() {
        return appContext != null && modelFile().length() == MODEL_BYTES;
    }

    /**
     * Download the model if needed, start llama-server if needed and wait
     * until it answers. Blocking; returns the Unix socket path.
     */
    public static synchronized String ensureRunning() throws Exception {
        if (!isAvailable()) {
            throw new IllegalStateException("llama-server is not part of this app build for "
                    + android.os.Build.SUPPORTED_ABIS[0]);
        }
        File socket = socketFile();
        if (process != null && process.isAlive() && isHealthy(socket)) {
            status = "ready";
            return socket.getAbsolutePath();
        }
        try {
            ensureModel();
            status = "starting";
            stopLocked();
            socket.delete();
            // Measured on a Galaxy S24 (Qwen3 0.6B Q4_K_M): 1 thread 13 tok/s,
            // 2 threads 24 tok/s, 4 threads under 0.1 tok/s. More threads than
            // the cores the app gets makes them wait on each other.
            int threads = Math.min(2, Runtime.getRuntime().availableProcessors());
            List<String> command = new ArrayList<>();
            command.add(serverBinary().getAbsolutePath());
            command.add("-m");
            command.add(modelFile().getAbsolutePath());
            command.add("--host");
            command.add(socket.getAbsolutePath());
            command.add("--alias");
            command.add(MODEL_NAME);
            command.add("-c");
            command.add(String.valueOf(CONTEXT));
            command.add("-t");
            command.add(String.valueOf(threads));
            command.add("-np");
            command.add("1");
            command.add("--jinja");
            ProcessBuilder builder = new ProcessBuilder(command)
                    .directory(dataDir())
                    .redirectErrorStream(true)
                    .redirectOutput(new File(dataDir(), "llama-server.log"));
            process = builder.start();
            long deadline = System.currentTimeMillis() + START_TIMEOUT_MS;
            while (System.currentTimeMillis() < deadline) {
                if (!process.isAlive()) {
                    throw new IOException("llama-server exited with " + process.exitValue()
                            + " (see llama-server.log)");
                }
                if (isHealthy(socket)) {
                    status = "ready";
                    Log.i(TAG, "llama-server ready on " + socket);
                    return socket.getAbsolutePath();
                }
                Thread.sleep(500);
            }
            throw new IOException("llama-server did not start within "
                    + (START_TIMEOUT_MS / 1000) + " s");
        } catch (Exception e) {
            status = "error: " + e.getMessage();
            Log.w(TAG, "local model unavailable", e);
            throw e;
        }
    }

    /** App-private llama directory; bind-mounted into the container. */
    public static File dataDir(Context context) {
        File dir = new File(context.getFilesDir(), "llama");
        dir.mkdirs();
        return dir;
    }

    /** Start downloading/starting in the background; returns current status. */
    public static String ensureRunningAsync() {
        if (!isAvailable()) {
            status = "error: llama-server is not part of this app build for "
                    + android.os.Build.SUPPORTED_ABIS[0];
            return status;
        }
        if (!"ready".equals(status) && !"downloading".equals(status)
                && !"starting".equals(status)) {
            status = isModelDownloaded() ? "starting" : "downloading";
            new Thread(() -> {
                try {
                    ensureRunning();
                } catch (Exception e) {
                    Log.w(TAG, "local model unavailable", e);
                }
            }, "g4f-local-llm").start();
        }
        return status;
    }

    /** Stop the server (frees the model's memory). */
    public static synchronized void stop() {
        stopLocked();
        status = "idle";
    }

    private static void stopLocked() {
        if (process != null) {
            process.destroy();
            process = null;
        }
    }

    private static void ensureModel() throws Exception {
        File model = modelFile();
        if (model.length() == MODEL_BYTES) return;
        status = "downloading";
        downloadPercent = 0;
        File partial = new File(model.getPath() + ".part");
        Log.i(TAG, "downloading " + MODEL_URL);
        HttpURLConnection c = (HttpURLConnection) new URL(MODEL_URL).openConnection();
        c.setConnectTimeout(20_000);
        c.setReadTimeout(60_000);
        c.setInstanceFollowRedirects(true);
        MessageDigest digest = MessageDigest.getInstance("SHA-256");
        try (InputStream in = c.getInputStream(); OutputStream out = new FileOutputStream(partial)) {
            byte[] buffer = new byte[1 << 16];
            long done = 0;
            int read;
            while ((read = in.read(buffer)) != -1) {
                out.write(buffer, 0, read);
                digest.update(buffer, 0, read);
                done += read;
                downloadPercent = (int) Math.min(100, done * 100 / MODEL_BYTES);
            }
        } finally {
            c.disconnect();
        }
        String hex = toHex(digest.digest());
        if (!MODEL_SHA256.equals(hex)) {
            partial.delete();
            throw new IOException("model checksum mismatch: " + hex);
        }
        if (!partial.renameTo(model)) {
            throw new IOException("cannot move the model into place");
        }
        downloadPercent = -1;
    }

    /** GET /health over the Unix socket. */
    private static boolean isHealthy(File socket) {
        if (!socket.exists()) return false;
        try (LocalSocket s = new LocalSocket()) {
            s.connect(new LocalSocketAddress(socket.getAbsolutePath(),
                    LocalSocketAddress.Namespace.FILESYSTEM));
            s.setSoTimeout(2000);
            s.getOutputStream().write(("GET /health HTTP/1.1\r\nHost: localhost\r\n"
                    + "Connection: close\r\n\r\n").getBytes(StandardCharsets.US_ASCII));
            byte[] head = new byte[64];
            int n = s.getInputStream().read(head);
            return n > 0 && new String(head, 0, n, StandardCharsets.US_ASCII).startsWith("HTTP/1.1 200");
        } catch (IOException e) {
            return false;
        }
    }

    private static File serverBinary() {
        return new File(appContext.getApplicationInfo().nativeLibraryDir, "libllama-server.so");
    }

    private static File dataDir() {
        return dataDir(appContext);
    }

    private static File modelFile() {
        return new File(dataDir(), MODEL_FILE);
    }

    private static File socketFile() {
        return new File(dataDir(), "llama.sock");
    }

    private static String toHex(byte[] bytes) {
        StringBuilder hex = new StringBuilder(bytes.length * 2);
        for (byte b : bytes) hex.append(String.format(Locale.US, "%02x", b));
        return hex.toString();
    }
}
