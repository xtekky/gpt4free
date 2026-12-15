package dev.g4f.android.hash;

import android.os.Handler;
import android.os.Looper;
import android.os.Process;
import android.util.Log;
import android.webkit.JavascriptInterface;
import android.webkit.WebView;

import org.json.JSONException;
import org.json.JSONObject;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicLong;

/**
 * {@code window.G4FNativeHasher}: bakes g4f.dev cakes (proof of work for
 * credits) natively, so phones whose WebView has no WebGPU still earn
 * credits at GPU speed (OpenGL ES 3.1 compute) or, without GPU compute, with
 * native CPU threads instead of the page's slow per-hash JavaScript.
 *
 * <p>The cake baker (dist/js/cake-baker.js) uses it in place of its Web
 * Workers: {@link #bake} starts a job and returns its id; progress and the
 * result arrive as {@code window.__g4fNativeHasherEvent(event)} calls. Only
 * pages under the allowed URL prefixes (the app's chat) can start jobs, jobs
 * wait while the app is in the background and stop when the page changes.
 */
public final class NativeHasher {
    public static final String JS_NAME = "G4FNativeHasher";
    private static final String TAG = "g4f-hasher";
    private static final long PROGRESS_INTERVAL_MS = 2000;
    private static final int CPU_BATCH = 8192;
    private static final int GPU_BATCH_MIN = 16384;
    private static final int GPU_BATCH_MAX = 1 << 22;
    /** Aim for short dispatches: long ones trip mobile GPU watchdogs. */
    private static final long GPU_TARGET_MS = 40;
    private static final int GPU_MAX_BAD_RESULTS = 3;

    private final WebView webView;
    private final String[] allowedPrefixes;
    private final Handler main = new Handler(Looper.getMainLooper());
    private final ExecutorService jobs = Executors.newCachedThreadPool(runnable -> {
        Thread thread = new Thread(() -> {
            Process.setThreadPriority(Process.THREAD_PRIORITY_BACKGROUND);
            runnable.run();
        }, "g4f-cake-job");
        thread.setDaemon(true);
        return thread;
    });
    private final Map<String, Job> running = new ConcurrentHashMap<>();
    private final AtomicLong ids = new AtomicLong();
    private final CountDownLatch gpuReady = new CountDownLatch(1);
    private final Object pauseLock = new Object();

    private volatile String pageUrl = "";
    private volatile boolean paused;
    private volatile GlesSha256 gpu;
    private volatile String gpuError = "";
    private volatile int gpuBatch = 65536;
    private int badGpuResults;

    public NativeHasher(WebView webView, String... allowedPrefixes) {
        this.webView = webView;
        this.allowedPrefixes = allowedPrefixes;
        jobs.execute(this::openGpu);
    }

    private void openGpu() {
        GlesSha256 candidate = new GlesSha256();
        try {
            candidate.open();
            gpu = candidate;
            Log.i(TAG, "GPU hashing ready on " + candidate.renderer());
        } catch (Throwable e) {
            candidate.close();
            gpuError = String.valueOf(e.getMessage());
            Log.i(TAG, "GPU hashing unavailable: " + gpuError);
        } finally {
            gpuReady.countDown();
        }
    }

    // --- Activity hooks (main thread) -----------------------------------

    /** Call from onPageStarted/onPageFinished: a new page stops all jobs. */
    public void onPage(String url) {
        String next = url == null ? "" : url;
        if (!next.equals(pageUrl)) cancelAll();
        pageUrl = next;
    }

    /** Jobs wait while the app is in the background (no hidden battery use). */
    public void setPaused(boolean value) {
        synchronized (pauseLock) {
            paused = value;
            pauseLock.notifyAll();
        }
    }

    public void destroy() {
        cancelAll();
        jobs.shutdownNow();
        GlesSha256 current = gpu;
        gpu = null;
        if (current != null) current.close();
    }

    // --- JavaScript interface --------------------------------------------

    /** {"gpu":bool,"gpuName":"","gpuError":"","threads":n} */
    @JavascriptInterface
    public String info() {
        try {
            gpuReady.await(5, TimeUnit.SECONDS);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
        GlesSha256 current = gpu;
        JSONObject info = new JSONObject();
        try {
            info.put("gpu", current != null);
            info.put("gpuName", current != null ? current.renderer() : "");
            info.put("gpuError", gpuError);
            info.put("threads", Runtime.getRuntime().availableProcessors());
        } catch (JSONException ignored) {
            // Plain values only.
        }
        return info.toString();
    }

    /**
     * Starts a job: {"uuid","salt","difficulty","workerId","useGPU"}.
     * Returns its id, or "" when the page may not use the hasher.
     */
    @JavascriptInterface
    public String bake(String jobJson) {
        if (!allowed()) return "";
        try {
            JSONObject spec = new JSONObject(jobJson);
            Job job = new Job(
                    "job-" + ids.incrementAndGet(),
                    spec.getString("uuid"),
                    spec.optString("salt", "g4f-default-salt"),
                    Math.max(0, Math.min(256, spec.optInt("difficulty", 4))),
                    spec.opt("workerId"),
                    spec.optBoolean("useGPU", false));
            running.put(job.id, job);
            jobs.execute(job);
            return job.id;
        } catch (JSONException | RuntimeException e) {
            Log.w(TAG, "bad bake request", e);
            return "";
        }
    }

    @JavascriptInterface
    public void cancel(String id) {
        Job job = id == null ? null : running.remove(id);
        if (job != null) job.cancelled = true;
    }

    // ---------------------------------------------------------------------

    private boolean allowed() {
        String url = pageUrl;
        for (String prefix : allowedPrefixes) {
            if (prefix != null && !prefix.isEmpty() && url.startsWith(prefix)) return true;
        }
        return false;
    }

    private void cancelAll() {
        for (Job job : running.values()) job.cancelled = true;
        running.clear();
    }

    private void emit(JSONObject event) {
        final String script = "window.__g4fNativeHasherEvent&&window.__g4fNativeHasherEvent("
                + event + ")";
        main.post(() -> {
            if (allowed()) webView.evaluateJavascript(script, null);
        });
    }

    private void waitWhilePaused(Job job) throws InterruptedException {
        synchronized (pauseLock) {
            while (paused && !job.cancelled) pauseLock.wait(1000);
        }
    }

    private synchronized boolean recordBadGpuResult() {
        badGpuResults++;
        if (badGpuResults >= GPU_MAX_BAD_RESULTS && gpu != null) {
            GlesSha256 current = gpu;
            gpu = null;
            gpuError = "GPU results failed verification";
            current.close();
            return true;
        }
        return false;
    }

    private final class Job implements Runnable, CakeHash.Cancel {
        final String id;
        final String uuid;
        final String salt;
        final int difficulty;
        final Object workerId;
        final boolean useGpu;
        volatile boolean cancelled;

        Job(String id, String uuid, String salt, int difficulty, Object workerId, boolean useGpu) {
            this.id = id;
            this.uuid = uuid;
            this.salt = salt;
            this.difficulty = difficulty;
            this.workerId = workerId;
            this.useGpu = useGpu;
        }

        @Override
        public boolean cancelled() {
            return cancelled;
        }

        @Override
        public void run() {
            try {
                bakeCake();
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            } catch (Throwable e) {
                Log.w(TAG, "cake job failed", e);
                if (!cancelled) emit(event("error").putQuiet("error", String.valueOf(e.getMessage())));
            } finally {
                running.remove(id);
            }
        }

        private void bakeCake() throws Exception {
            String prefix = CakeHash.prefix(uuid, salt);
            boolean gpuWanted = useGpu;
            if (gpuWanted && gpu == null) {
                gpuReady.await(5, TimeUnit.SECONDS);
                if (gpu == null) {
                    emit(event("gpu-failed").putQuiet("error", gpuError));
                    gpuWanted = false;
                }
            }
            long nonce = 0;
            long scanned = 0;
            long windowStart = System.currentTimeMillis();
            long windowScanned = 0;
            while (!cancelled) {
                waitWhilePaused(this);
                if (cancelled) return;
                long boundary = CakeHash.nextDigitBoundary(nonce);
                GlesSha256 device = gpuWanted ? gpu : null;
                long found = -1;
                String hash = null;
                int count;
                if (device != null && nonce <= GlesSha256.MAX_NONCE) {
                    count = (int) Math.min(gpuBatch,
                            Math.min(boundary - nonce, GlesSha256.MAX_NONCE - nonce + 1));
                    long started = System.nanoTime();
                    GlesSha256.Hit[] hits;
                    try {
                        hits = device.search(prefix, nonce, count, difficulty);
                    } catch (Exception e) {
                        if (gpu == device && recordBadGpuResult()) {
                            emit(event("gpu-failed").putQuiet("error", gpuError));
                        }
                        gpuWanted = gpu != null;
                        continue;
                    }
                    tuneGpuBatch(count, System.nanoTime() - started);
                    for (GlesSha256.Hit hit : hits) {
                        if (!CakeHash.verify(prefix, hit.nonce, difficulty, hit.hash)) {
                            if (recordBadGpuResult()) {
                                emit(event("gpu-failed").putQuiet("error", gpuError));
                            }
                            continue;
                        }
                        // Several hits: keep the smallest, like a sequential scan.
                        if (found < 0 || hit.nonce < found) {
                            found = hit.nonce;
                            hash = hit.hash;
                        }
                    }
                } else {
                    count = (int) Math.min(CPU_BATCH, boundary - nonce);
                    CakeHash.Found result = CakeHash.search(prefix, nonce, count, difficulty, this);
                    if (cancelled) return;
                    if (result != null) {
                        found = result.nonce;
                        hash = result.hash;
                    }
                }
                if (found >= 0) {
                    emit(event("result")
                            .putQuiet("uuid", uuid)
                            .putQuiet("salt", salt)
                            .putQuiet("nonce", found)
                            .putQuiet("hash", hash)
                            .putQuiet("ok", true)
                            .putQuiet("gpu", device != null));
                    return;
                }
                nonce += count;
                scanned += count;
                windowScanned += count;
                long now = System.currentTimeMillis();
                if (now - windowStart >= PROGRESS_INTERVAL_MS) {
                    long rate = windowScanned * 1000 / Math.max(1, now - windowStart);
                    emit(event("progress")
                            .putQuiet("nonce", nonce)
                            .putQuiet("scanned", scanned)
                            .putQuiet("rate", rate));
                    windowStart = now;
                    windowScanned = 0;
                }
            }
        }

        private EventJson event(String type) {
            EventJson event = new EventJson();
            event.putQuiet("id", id).putQuiet("type", type).putQuiet("workerId", workerId);
            return event;
        }
    }

    private void tuneGpuBatch(int count, long nanos) {
        if (count < gpuBatch) return; // shortened by a digit boundary
        long ms = nanos / 1_000_000;
        if (ms < GPU_TARGET_MS / 2 && gpuBatch < GPU_BATCH_MAX) {
            gpuBatch = gpuBatch * 2;
        } else if (ms > GPU_TARGET_MS * 2 && gpuBatch > GPU_BATCH_MIN) {
            gpuBatch = gpuBatch / 2;
        }
    }

    /** JSONObject with chainable puts that never throw. */
    private static final class EventJson extends JSONObject {
        EventJson putQuiet(String key, Object value) {
            try {
                put(key, value == null ? JSONObject.NULL : value);
            } catch (JSONException ignored) {
                // Keys are constants and values plain.
            }
            return this;
        }
    }
}
