package dev.g4f.android;

import android.content.Context;
import java.io.File;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/** Catalog + on-device storage accounting for local models:
 *  llama.cpp (native GGUF file), WebGPU (Bonsai/WebLLM, cached by the
 *  chat WebView in Cache Storage / IndexedDB) and Chrome AI
 *  (Gemini Nano, system-managed by Chrome/WebView). */
public final class LocalModels {
    public enum Engine { LLAMACPP, WEBGPU, CHROME_AI }

    public static final class Model {
        public final String id, name, detail;
        public final Engine engine;
        /** Approximate download size in bytes, -1 = system-managed. */
        public final long downloadBytes;
        Model(String id, String name, Engine e, long bytes, String detail) {
            this.id=id; this.name=name; this.engine=e; this.downloadBytes=bytes; this.detail=detail;
        }
    }

    public static List<Model> catalog() {
        List<Model> m = new ArrayList<>();
        m.add(new Model(LocalLlm.MODEL_NAME, "Qwen3 0.6B Q4_K_M", Engine.LLAMACPP,
                LocalLlm.MODEL_BYTES, "llama.cpp · GGUF, runs in the app"));
        m.add(new Model("bonsai-1.7b", "Bonsai 1.7B (1-bit)", Engine.WEBGPU,
                240_000_000L, "WebGPU · Transformers.js, cached in the chat WebView"));
        m.add(new Model("Llama-3.2-1B-Instruct-q4f16_1-MLC", "Llama 3.2 1B q4f16", Engine.WEBGPU,
                880_000_000L, "WebGPU · WebLLM"));
        m.add(new Model("Llama-3.2-3B-Instruct-q4f16_1-MLC", "Llama 3.2 3B q4f16", Engine.WEBGPU,
                2_260_000_000L, "WebGPU · WebLLM"));
        m.add(new Model("Llama-3.1-8B-Instruct-q4f32_1-MLC", "Llama 3.1 8B q4f32", Engine.WEBGPU,
                4_900_000_000L, "WebGPU · WebLLM (chat default)"));
        m.add(new Model("gemini-nano", "Gemini Nano", Engine.CHROME_AI,
                -1L, "Chrome AI · Prompt API, downloaded/managed by Chrome"));
        return m;
    }

    /** Bytes actually on device for a model; -1 = unknown/system-managed.
     *  WebGPU models share the WebView cache, so per-model bytes come from
     *  the JS probe (see ModelsView); native side reports the total. */
    public static long downloadedBytes(Context context, Model model) {
        if (model.engine == Engine.LLAMACPP) return LocalLlm.downloadedBytes();
        return -1L;
    }

    public static boolean isDownloaded(Context context, Model model) {
        return model.engine == Engine.LLAMACPP && LocalLlm.isModelDownloaded();
    }

    /** Total bytes of the WebView profile (Cache Storage + IndexedDB +
     *  HTTP cache): where WebGPU model weights live. */
    public static long webViewStorageBytes(Context context) {
        File dir = new File(context.getDataDir(), "app_webview");
        return dirSize(dir);
    }

    public static long dirSize(File file) {
        if (file == null || !file.exists()) return 0L;
        if (file.isFile()) return file.length();
        long total = 0L;
        File[] children = file.listFiles();
        if (children != null) for (File c : children) total += dirSize(c);
        return total;
    }

    public static String formatBytes(long bytes) {
        if (bytes < 0) return "system-managed";
        if (bytes < 1024) return bytes + " B";
        String[] units = {"KB","MB","GB","TB"};
        double v = bytes;
        int i = -1;
        while (v >= 1024 && i < units.length - 1) { v /= 1024; i++; }
        return String.format(Locale.US, v >= 100 ? "%.0f %s" : "%.1f %s", v, units[i]);
    }

    private LocalModels() {}
}
