package dev.g4f.android.container;

import android.content.Context;
import android.graphics.Color;
import android.graphics.Typeface;
import android.view.Gravity;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import dev.g4f.android.LocalLlm;
import dev.g4f.android.LocalModels;

import java.util.HashMap;
import java.util.Map;

/** Downloaded local models with sizes and a download/delete button each:
 *  llama.cpp (native GGUF), WebGPU (Bonsai/WebLLM in the chat WebView
 *  cache) and Chrome AI (Gemini Nano, system-managed). WebGPU/Chrome-AI
 *  state and downloads go through JS in the chat WebView (see
 *  ContainerActivity's G4FModels bridge); llama.cpp is native. */
public final class ModelsView extends ScrollView {

    public interface Listener {
        /** Download (or delete) a WebGPU / Chrome-AI model via chat JS. */
        void onWebDownload(LocalModels.Model model);
        void onWebDelete(LocalModels.Model model);
        /** Re-probe WebGPU cache + Chrome-AI availability in the chat. */
        void onRefresh();
    }

    private final Listener listener;
    private final LinearLayout list;
    private final TextView summary;
    /** model id -> status line from the JS probe / download progress. */
    private final Map<String, String> webStatus = new HashMap<>();
    /** model id -> downloaded bytes from the JS probe (-1 unknown). */
    private final Map<String, Long> webBytes = new HashMap<>();

    public ModelsView(Context context, Listener listener) {
        super(context);
        this.listener = listener;
        setBackgroundColor(Color.parseColor("#101411"));
        setFillViewport(true);
        LinearLayout root = new LinearLayout(context);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(16, 12, 16, 24);
        addView(root, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        TextView title = new TextView(context);
        title.setText("Local models");
        title.setTextColor(Color.parseColor("#c4f06c"));
        title.setTextSize(18f);
        title.setTypeface(null, Typeface.BOLD);
        root.addView(title);

        summary = new TextView(context);
        summary.setTextColor(Color.parseColor("#8b9a8c"));
        summary.setTextSize(12f);
        summary.setPadding(0, 4, 0, 8);
        root.addView(summary);

        Button refresh = new Button(context);
        refresh.setText("Refresh");
        refresh.setTextSize(11f);
        refresh.setAllCaps(false);
        refresh.setOnClickListener(v -> { render(); listener.onRefresh(); });
        root.addView(refresh);

        list = new LinearLayout(context);
        list.setOrientation(LinearLayout.VERTICAL);
        root.addView(list);
        render();
    }

    /** JS probe/download update for one WebGPU or Chrome-AI model. */
    public void setWebStatus(String modelId, String status, long bytes) {
        if (status != null) webStatus.put(modelId, status);
        if (bytes >= 0) webBytes.put(modelId, bytes);
        render();
    }

    public void render() {
        Context context = getContext();
        long webViewBytes = LocalModels.webViewStorageBytes(context);
        summary.setText("llama.cpp: " + LocalModels.formatBytes(LocalLlm.downloadedBytes())
                + " downloaded · WebView storage (WebGPU models): "
                + LocalModels.formatBytes(webViewBytes)
                + " · Chrome AI: system-managed");
        list.removeAllViews();
        String section = null;
        for (LocalModels.Model model : LocalModels.catalog()) {
            String head = model.engine == LocalModels.Engine.LLAMACPP ? "llama.cpp"
                    : model.engine == LocalModels.Engine.WEBGPU ? "WebGPU" : "Chrome AI";
            if (!head.equals(section)) {
                section = head;
                TextView h = new TextView(context);
                h.setText(head);
                h.setTextColor(Color.parseColor("#c4f06c"));
                h.setTextSize(14f);
                h.setTypeface(null, Typeface.BOLD);
                h.setPadding(0, 16, 0, 4);
                list.addView(h);
            }
            list.addView(row(context, model));
        }
    }

    private LinearLayout row(Context context, LocalModels.Model model) {
        LinearLayout row = new LinearLayout(context);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.CENTER_VERTICAL);
        row.setPadding(0, 8, 0, 8);

        LinearLayout texts = new LinearLayout(context);
        texts.setOrientation(LinearLayout.VERTICAL);
        TextView name = new TextView(context);
        name.setText(model.name);
        name.setTextColor(Color.parseColor("#f5f4ed"));
        name.setTextSize(14f);
        texts.addView(name);
        TextView detail = new TextView(context);
        detail.setText(statusLine(model));
        detail.setTextColor(Color.parseColor("#8b9a8c"));
        detail.setTextSize(12f);
        texts.addView(detail);
        row.addView(texts, new LinearLayout.LayoutParams(
                0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        boolean downloaded = isDownloaded(model);
        Button download = new Button(context);
        download.setText(downloaded ? "Downloaded ✓" : "Download");
        download.setTextSize(11f);
        download.setAllCaps(false);
        download.setMinWidth(0);
        download.setMinimumWidth(0);
        download.setPadding(12, 2, 12, 2);
        download.setEnabled(!downloaded);
        download.setOnClickListener(v -> {
            if (model.engine == LocalModels.Engine.LLAMACPP) {
                LocalLlm.downloadModelAsync();
                render();
            } else {
                listener.onWebDownload(model);
            }
        });
        row.addView(download);

        if (downloaded && model.engine != LocalModels.Engine.CHROME_AI) {
            Button delete = new Button(context);
            delete.setText("Delete");
            delete.setTextSize(11f);
            delete.setAllCaps(false);
            delete.setMinWidth(0);
            delete.setMinimumWidth(0);
            delete.setPadding(12, 2, 12, 2);
            delete.setOnClickListener(v -> {
                if (model.engine == LocalModels.Engine.LLAMACPP) {
                    LocalLlm.deleteModel();
                    render();
                } else {
                    listener.onWebDelete(model);
                }
            });
            row.addView(delete);
        }
        return row;
    }

    private boolean isDownloaded(LocalModels.Model model) {
        if (model.engine == LocalModels.Engine.LLAMACPP) {
            return LocalLlm.isModelDownloaded();
        }
        String status = webStatus.get(model.id);
        return status != null && (status.startsWith("downloaded")
                || status.equals("available"));
    }

    private String statusLine(LocalModels.Model model) {
        String size = model.downloadBytes < 0
                ? "size: system-managed"
                : "download: ~" + LocalModels.formatBytes(model.downloadBytes);
        if (model.engine == LocalModels.Engine.LLAMACPP) {
            long bytes = LocalLlm.downloadedBytes();
            String state = LocalLlm.isModelDownloaded()
                    ? "downloaded · " + LocalModels.formatBytes(bytes)
                    : bytes > 0 ? "partial · " + LocalModels.formatBytes(bytes)
                            + " (" + LocalLlm.status() + ")"
                    : "not downloaded";
            if ("downloading".equals(LocalLlm.status())) {
                state = "downloading " + Math.max(0, LocalLlm.downloadPercent()) + "%";
            }
            return model.detail + "\n" + size + " · " + state;
        }
        Long bytes = webBytes.get(model.id);
        String state = webStatus.get(model.id);
        if (state == null) state = "checking in chat…";
        if (bytes != null && bytes > 0) {
            state += " · " + LocalModels.formatBytes(bytes) + " cached";
        }
        return model.detail + "\n" + size + " · " + state;
    }
}
