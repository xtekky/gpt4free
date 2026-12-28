package dev.g4f.android.container;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.ComponentName;
import android.content.Context;
import android.content.Intent;
import android.content.ServiceConnection;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.IBinder;
import android.provider.MediaStore;
import android.util.Log;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.inputmethod.InputMethodManager;
import android.webkit.JavascriptInterface;
import android.webkit.ValueCallback;
import android.webkit.WebChromeClient;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.FrameLayout;
import android.widget.HorizontalScrollView;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;

import androidx.core.content.FileProvider;

import dev.g4f.android.AddressBar;
import dev.g4f.android.AppUpdater;

import java.io.File;
import java.io.IOException;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/** Entry point for the Debian container version of the app. */
public final class ContainerActivity extends Activity {

    private static final String TAG = "g4f-container-ui";
    private static final int NOTIFICATION_REQUEST = 3301;
    private static final int MOBILE_MCP_CAMERA_REQUEST = 3302;
    private static final int FILE_CHOOSER_REQUEST = 3303;
    private static final int DOWNLOADS_REQUEST = 3304;

    private ValueCallback<Uri[]> filePathCallback;
    private Uri cameraImageUri;

    private ContainerService service;
    private boolean bound;
    private WebView contentView;
    private dev.g4f.android.hash.NativeHasher cakeHasher;
    private StoreView storeView;
    private ModelsView modelsView;
    private AddressBar closeButton;
    private Button fullscreenExitButton;
    private View fullscreenView;
    private View actionChrome;
    private HorizontalScrollView tabScroller;
    private View keyRow;
    private WebChromeClient.CustomViewCallback fullscreenCallback;
    private boolean nativeFullscreen;
    private FrameLayout stage;
    private LinearLayout tabBar;
    private TextView statusText;
    private TextView progressText;
    private CheckBox desktopCheckBox;

    private final Map<Integer, TerminalView> terminals = new LinkedHashMap<>();
    private final Map<Integer, String> sessionLabels = new LinkedHashMap<>();
    private final Map<Integer, Button> tabButtons = new LinkedHashMap<>();
    private final Map<String, Button> fixedButtons = new LinkedHashMap<>();
    private TerminalView activeTerminal;
    private String activeFixedTab;
    private Button ctrlButton;
    private Button altButton;
    private Button selectButton;
    private boolean ctrlPressed;
    private boolean altPressed;
    private boolean startingShell;

    // ── Automation WebViews (CDP targets) ─────────────────────────────
    // The app's WebView DevTools socket is the only browser available in the
    // container. The hidden content WebView exposes window.G4FAutomation so
    // the container's CDPSession can create dedicated automation WebViews.
    // Each target gets its own background window: attached (real layout
    // size, keeps processing) but INVISIBLE behind the stage UI, never
    // brought to front, never focused — no focus steal while processing.
    // showTarget() surfaces it only when a login needs the user.
    private final Map<String, WebView> automationWebViews = new LinkedHashMap<>();
    private final Map<String, ViewGroup> automationWindows = new LinkedHashMap<>();
    private int automationRefCount = 0;

    private final ServiceConnection connection = new ServiceConnection() {
        @Override
        public void onServiceConnected(ComponentName name, IBinder binder) {
            service = ((ContainerService.LocalBinder) binder).getService();
            bound = true;
            service.registerListener(serviceListener);
            service.autoStartIfReady();
            syncSessions();
        }

        @Override
        public void onServiceDisconnected(ComponentName name) {
            bound = false;
        }
    };

    private final ContainerService.Listener serviceListener = new ContainerService.Listener() {
        @Override
        public void onProgress(String message) {
            runOnUiThread(() -> progressText.setText(message));
        }

        @Override
        public void onState(String state) {
            runOnUiThread(() -> statusText.setText(state));
        }

        @Override
        public void onTerminalData(int sessionId, byte[] data) {
            TerminalView view = terminals.get(sessionId);
            if (view != null) view.write(data);
        }

        @Override
        public void onTerminalExit(int sessionId, int exitCode, boolean stopped) {
            TerminalView view = terminals.get(sessionId);
            if (view != null) view.showProcessExit(exitCode, stopped);
        }

        @Override
        public void onSessionsChanged() {
            runOnUiThread(ContainerActivity.this::syncSessions);
        }
    };

    private final TerminalView.Listener terminalListener = new TerminalView.Listener() {
        @Override
        public void onInput(int sessionId, byte[] data) {
            if (service != null) service.writeBytes(sessionId, data);
        }

        @Override
        public void onResize(int sessionId, int cols, int rows) {
            if (service != null) service.resize(sessionId, cols, rows);
        }

        @Override
        public void onCopy(String text) {
            copyToClipboard(text);
        }

        @Override
        public void onPaste(TerminalView view) {
            pasteClipboard(view);
            view.clearSelection();
        }
    };

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        if (!containerUsable()) {
            // Built without the container, or no rootfs for this ABI (32-bit
            // phones): the launcher opens the classic chat instead.
            startActivity(new Intent(this, dev.g4f.android.MainActivity.class)
                    .putExtra(dev.g4f.android.MainActivity.EXTRA_FROM_LAUNCHER, true));
            finish();
            return;
        }
        // Expose @webview_devtools_remote_<pid> so CDPSession in the container
        // can attach to the app's WebView (no installable Chrome on Android).
        WebView.setWebContentsDebuggingEnabled(isWebViewDebugEnabled());
        requestNotificationsIfNeeded();
        requestMobileMcpCameraIfNeeded();
        buildUi();
        startAndBindService();
        // At most once a day, silently offer a newer GitHub release APK.
        AppUpdater.checkOnLaunch(this);
    }

    private boolean containerUsable() {
        if (!dev.g4f.android.BuildConfig.WITH_CONTAINER) return false;
        try {
            ContainerCatalog.load(this);
            return true;
        } catch (Exception e) {
            android.util.Log.i("g4f-container", "container unavailable, opening the classic chat: " + e);
            return false;
        }
    }

    @Override
    protected void onResume() {
        super.onResume();
        if (cakeHasher != null) cakeHasher.setPaused(false);
        // Picks up a downloaded update after the user grants the
        // "install unknown apps" permission in Settings.
        AppUpdater.onResume(this);
    }

    /** Let the container use the phone's Download folder. */
    private void openDownloadsAccess() {
        if (DownloadsAccess.granted(this)) {
            showDownloadsState();
            return;
        }
        new AlertDialog.Builder(this)
                .setTitle("Use the Download folder?")
                .setMessage("Programs in the container, including AI agents, can then read, "
                        + "change and delete the files in the phone's Download folder.\n\n"
                        + (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R
                            ? "Android only offers this as \"All files access\". G4F passes "
                                + "nothing but the Download folder to the container."
                            : "Android asks for access to all files. G4F passes nothing but the "
                                + "Download folder to the container."))
                .setNegativeButton("Cancel", null)
                .setPositiveButton("Continue", (dialog, which) ->
                        DownloadsAccess.request(this, DOWNLOADS_REQUEST))
                .show();
    }

    private void showDownloadsState() {
        Toast.makeText(this, DownloadsAccess.granted(this)
                ? "Downloads are in " + DownloadsAccess.CONTAINER_PATH
                    + " in new terminals. Tap Stop, then API or Desktop, to use them there too."
                : "No access to the Download folder", Toast.LENGTH_LONG).show();
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] results) {
        super.onRequestPermissionsResult(requestCode, permissions, results);
        if (requestCode == DOWNLOADS_REQUEST) showDownloadsState();
    }

    private void requestNotificationsIfNeeded() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU
                && checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS)
                != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[] { Manifest.permission.POST_NOTIFICATIONS },
                    NOTIFICATION_REQUEST);
        }
    }

    /** Camera permission is needed by the flashlight MCP tools. */
    private void requestMobileMcpCameraIfNeeded() {
        if (checkSelfPermission(Manifest.permission.CAMERA)
                != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[] { Manifest.permission.CAMERA },
                    MOBILE_MCP_CAMERA_REQUEST);
        }
    }

    private void buildUi() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(Color.parseColor("#101411"));

        statusText = new TextView(this);
        statusText.setTextColor(Color.parseColor("#c4f06c"));
        statusText.setTextSize(15f);
        statusText.setPadding(16, 14, 16, 4);
        root.addView(statusText);

        progressText = new TextView(this);
        progressText.setTextColor(Color.parseColor("#8b9a8c"));
        progressText.setTextSize(12f);
        progressText.setPadding(16, 0, 16, 10);
        root.addView(progressText);

        LinearLayout actions = new LinearLayout(this);
        actions.setOrientation(LinearLayout.HORIZONTAL);
        actions.setPadding(10, 0, 10, 10);

        desktopCheckBox = new CheckBox(this);
        desktopCheckBox.setText("Desktop");
        desktopCheckBox.setTextColor(Color.parseColor("#d6dad3"));
        actions.addView(desktopCheckBox);

        actions.addView(button("Install", v ->
                confirmInstall(desktopCheckBox.isChecked())));
        actions.addView(button("Classic", v ->
                startActivity(new Intent(this, dev.g4f.android.MainActivity.class))));
        actions.addView(button("Downloads", v -> openDownloadsAccess()));
        actions.addView(button("Update", v -> AppUpdater.checkManually(this)));
        actions.addView(button("Stop", v -> closeAll()));
        HorizontalScrollView actionScroller = new HorizontalScrollView(this);
        actionScroller.addView(actions);
        actionChrome = actionScroller;
        root.addView(actionScroller);

        buildTabBar();
        root.addView(tabScroller);

        stage = new FrameLayout(this);
        stage.setBackgroundColor(Color.parseColor("#101411"));
        root.addView(stage, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        fullscreenExitButton = new Button(this);
        fullscreenExitButton.setText("✕ Exit");
        fullscreenExitButton.setTextSize(11f);
        fullscreenExitButton.setAllCaps(false);
        fullscreenExitButton.setOnClickListener(v -> setNativeFullscreen(false));
        FrameLayout.LayoutParams fullscreenParams = new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.WRAP_CONTENT, FrameLayout.LayoutParams.WRAP_CONTENT,
                Gravity.TOP | Gravity.END);
        fullscreenParams.setMargins(0, 8, 8, 0);
        stage.addView(fullscreenExitButton, fullscreenParams);
        fullscreenExitButton.setVisibility(View.GONE);

        keyRow = buildKeyRow();
        root.addView(keyRow);

        setContentView(root);
        // A hidden 127.0.0.1 page keeps a control target with the automation
        // bridge available even before the user opens Home or Chat.
        prepareAutomationControlPage();
    }

    private void buildTabBar() {
        tabScroller = new HorizontalScrollView(this);
        tabScroller.setHorizontalScrollBarEnabled(false);
        tabScroller.setBackgroundColor(Color.parseColor("#181d19"));
        tabBar = new LinearLayout(this);
        tabBar.setOrientation(LinearLayout.HORIZONTAL);
        tabBar.setPadding(6, 4, 6, 4);
        tabScroller.addView(tabBar);

        addFixedButton("home", "Home", v -> openHome());
        addFixedButton("chat", "Chat", v -> openChat());
        addFixedButton("api", "API", v -> showApi());
        addFixedButton("desktop", "Desktop", v -> openDesktop());
        addFixedButton("store", "Store", v -> openStore());
        addFixedButton("models", "Models", v -> openModels());

        tabBar.addView(tabButton("Full", v -> toggleFullscreen()));
        tabBar.addView(tabButton("+ Shell", v -> newShell()));
        tabBar.addView(tabButton("Close", v -> closeActive()));
        tabBar.addView(tabButton("Close All", v -> closeAll()));
    }

    private void addFixedButton(String name, String label, View.OnClickListener listener) {
        Button button = tabButton(label, listener);
        fixedButtons.put(name, button);
        tabBar.addView(button);
    }

    private Button tabButton(String label, View.OnClickListener listener) {
        Button button = new Button(this);
        button.setText(label);
        button.setTextSize(12f);
        button.setAllCaps(false);
        button.setMinWidth(0);
        button.setMinimumWidth(0);
        button.setPadding(18, 4, 18, 4);
        button.setTextColor(Color.parseColor("#c4f06c"));
        button.setBackgroundColor(Color.TRANSPARENT);
        button.setOnClickListener(listener);
        return button;
    }

    private View buildKeyRow() {
        HorizontalScrollView scroller = new HorizontalScrollView(this);
        scroller.setBackgroundColor(Color.parseColor("#181d19"));
        scroller.setHorizontalScrollBarEnabled(false);
        LinearLayout keys = new LinearLayout(this);
        keys.setOrientation(LinearLayout.HORIZONTAL);
        keys.setPadding(6, 4, 6, 4);
        scroller.addView(keys);
        keys.addView(keyButton("Esc", "esc"));
        keys.addView(keyButton("Tab", "tab"));
        ctrlButton = keyButton("Ctrl", "ctrl");
        keys.addView(ctrlButton);
        altButton = keyButton("Alt", "alt");
        keys.addView(altButton);
        keys.addView(keyButton("←", "left"));
        keys.addView(keyButton("↑", "up"));
        keys.addView(keyButton("↓", "down"));
        keys.addView(keyButton("→", "right"));
        keys.addView(keyButton("Home", "home"));
        keys.addView(keyButton("End", "end"));
        keys.addView(keyButton("^C", "ctrlc"));
        keys.addView(keyButton("^D", "ctrld"));
        selectButton = keyButton("Select", "select");
        keys.addView(selectButton);
        keys.addView(keyButton("Copy", "copy"));
        keys.addView(keyButton("All", "all"));
        keys.addView(keyButton("Paste", "paste"));
        return scroller;
    }

    private Button keyButton(String label, final String name) {
        Button button = tabButton(label, v -> handleKeyButton(name));
        button.setTextSize(11f);
        button.setPadding(14, 2, 14, 2);
        return button;
    }

    private void handleKeyButton(String name) {
        TerminalView view = requireActiveTerminal();
        if (view == null) return;
        if ("ctrl".equals(name)) {
            ctrlPressed = !ctrlPressed;
            if (ctrlPressed) altPressed = false;
            applyModifiers(view);
            return;
        }
        if ("alt".equals(name)) {
            altPressed = !altPressed;
            if (altPressed) ctrlPressed = false;
            applyModifiers(view);
            return;
        }
        if ("select".equals(name)) {
            view.toggleSelectionMode();
            styleModifierButtons();
            return;
        }
        if ("copy".equals(name)) {
            if (!view.copySelection()) toast("Nothing selected");
            return;
        }
        if ("all".equals(name)) {
            view.selectAll();
            return;
        }
        if ("paste".equals(name)) {
            pasteClipboard(view);
            return;
        }
        view.setCtrl(ctrlPressed);
        view.setAlt(altPressed);
        view.sendKey(name);
        ctrlPressed = false;
        altPressed = false;
        view.clearModifiers();
        styleModifierButtons();
        view.requestFocus();
    }

    private void applyModifiers(TerminalView view) {
        view.setCtrl(ctrlPressed);
        view.setAlt(altPressed);
        styleModifierButtons();
    }

    private void styleModifierButtons() {
        if (ctrlButton != null) {
            ctrlButton.setTextColor(Color.parseColor(ctrlPressed ? "#ffffff" : "#c4f06c"));
            ctrlButton.setBackgroundColor(Color.parseColor(ctrlPressed ? "#31402f" : "#00000000"));
        }
        if (altButton != null) {
            altButton.setTextColor(Color.parseColor(altPressed ? "#ffffff" : "#c4f06c"));
            altButton.setBackgroundColor(Color.parseColor(altPressed ? "#31402f" : "#00000000"));
        }
        if (selectButton != null) {
            boolean on = activeTerminal != null && activeTerminal.isSelectionMode();
            selectButton.setTextColor(Color.parseColor(on ? "#ffffff" : "#c4f06c"));
            selectButton.setBackgroundColor(Color.parseColor(on ? "#31402f" : "#00000000"));
        }
    }

    private TerminalView requireActiveTerminal() {
        if (contentVisible()) return null;
        if (activeTerminal != null) return activeTerminal;
        if (!terminals.isEmpty()) {
            TerminalView view = terminals.values().iterator().next();
            showTerminal(view, false);
            return view;
        }
        return null;
    }

    private void newShell() {
        if (service == null) {
            toast("Container is starting");
            return;
        }
        startingShell = true;
        try {
            int id = service.newSession("shell");
            TerminalView view = terminals.get(id);
            if (view != null) showTerminal(view, true);
        } catch (IllegalStateException error) {
            toast(error.getMessage());
        } finally {
            startingShell = false;
        }
    }

    private void showApi() {
        if (service == null) {
            toast("Container is starting");
            return;
        }
        try {
            int id = service.ensureSession("api");
            TerminalView view = terminals.get(id);
            if (view != null) showTerminal(view, true);
        } catch (IllegalStateException error) {
            toast(error.getMessage());
        }
    }

    private void closeActive() {
        if (activeTerminal == null || service == null) return;
        service.close(activeTerminal.sessionId());
    }

    private void closeAll() {
        if (service != null) service.closeAllSessions();
        hideContent();
        if (storeView != null) storeView.setVisibility(View.GONE);
        if (modelsView != null) modelsView.setVisibility(View.GONE);
        activeTerminal = null;
        activeFixedTab = null;
        styleTabs();
    }

    private void openHome() {
        // The site's Home page is mounted by the same API server as Chat.
        if (service == null) {
            toast("Container is starting");
            return;
        }
        try {
            service.ensureSession("api");
        } catch (IllegalStateException error) {
            toast(error.getMessage());
            return;
        }
        openLocal("/");
        activeFixedTab = "home";
        styleTabs();
    }

    private void openChat() {
        // The chat GUI is served by the container API, so make sure that
        // session is running before loading the bundled page.
        if (service == null) {
            toast("Container is starting");
            return;
        }
        try {
            service.ensureSession("api");
        } catch (IllegalStateException error) {
            toast(error.getMessage());
            return;
        }
        openLocal("/chat/");
        activeFixedTab = "chat";
        styleTabs();
    }

    private void openDesktop() {
        if (service == null || service.manager() == null
                || !service.manager().isDesktopInstalled()) {
            toast("Enable Desktop and reinstall to add XFCE + noVNC");
            return;
        }
        // The noVNC client is served by the g4f API itself at /desktop/, so the
        // API session must be running before the WebView loads that URL.
        try {
            service.ensureSession("api");
            service.ensureSession("desktop");
        } catch (IllegalStateException error) {
            toast(error.getMessage());
        }
        openLocal("/desktop/");
        activeFixedTab = "desktop";
        styleTabs();
    }

    // ── Local models (llama.cpp / WebGPU / Chrome AI) ──────────────────

    private void openModels() {
        ensureModelsView();
        hideKeyboard();
        if (contentView != null) contentView.setVisibility(View.GONE);
        if (closeButton != null) closeButton.setVisibility(View.GONE);
        if (storeView != null) storeView.setVisibility(View.GONE);
        for (TerminalView view : terminals.values()) view.setVisibility(View.GONE);
        activeTerminal = null;
        modelsView.setVisibility(View.VISIBLE);
        modelsView.bringToFront();
        activeFixedTab = "models";
        styleTabs();
        modelsView.render();
        probeWebModels();
    }

    private void ensureModelsView() {
        if (modelsView != null) return;
        modelsView = new ModelsView(this, new ModelsView.Listener() {
            @Override public void onWebDownload(dev.g4f.android.LocalModels.Model model) {
                downloadWebModel(model);
            }
            @Override public void onWebDelete(dev.g4f.android.LocalModels.Model model) {
                deleteWebModel(model);
            }
            @Override public void onRefresh() { probeWebModels(); }
        });
        modelsView.setVisibility(View.GONE);
        stage.addView(modelsView, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT));
    }

    /** JS bridge: chat page reports WebGPU cache / Chrome-AI state here. */
    class ModelsBridge {
        @android.webkit.JavascriptInterface
        public void report(String modelId, String status, double bytes) {
            runOnUiThread(() -> {
                if (modelsView != null) {
                    modelsView.setWebStatus(modelId, status, (long) bytes);
                }
            });
        }
    }

    private void evalInChat(String js) {
        ensureContentView();
        String url = contentView.getUrl();
        if (url == null || !(url.contains("/chat") )) {
            // Model caches are per-origin: probe/download must run on the
            // chat origin, so load it (hidden) first.
            openChat();
            toast("Opening chat to manage WebGPU / Chrome-AI models");
            return;
        }
        contentView.evaluateJavascript(js, null);
    }

    /** Ask the chat page what is cached (WebGPU) / available (Chrome AI). */
    private void probeWebModels() {
        evalInChat("(async()=>{const R=(id,s,b)=>window.G4FModels&&G4FModels.report(id,s,b||0);"
            + "try{const names=await caches.keys();let total=0;const per={};"
            + "for(const n of names){const c=await caches.open(n);"
            + "for(const req of await c.keys()){try{const r=await c.match(req);"
            + "const b=r?(await r.clone().blob()).size:0;total+=b;"
            + "const u=req.url.toLowerCase();"
            + "for(const id of ['bonsai-1.7b','llama-3.2-1b','llama-3.2-3b','llama-3.1-8b'])"
            + "if(u.includes(id.split('-instruct')[0]))per[id]=(per[id]||0)+b;}catch(e){}}}"
            + "for(const id of ['bonsai-1.7b','Llama-3.2-1B-Instruct-q4f16_1-MLC',"
            + "'Llama-3.2-3B-Instruct-q4f16_1-MLC','Llama-3.1-8B-Instruct-q4f32_1-MLC']){"
            + "const b=per[id.toLowerCase().split('-instruct')[0]]||0;"
            + "R(id,b>0?'downloaded':'not downloaded',b);}}"
            + "catch(e){R('bonsai-1.7b','cache check failed: '+e,0);}"
            + "try{if(!self.LanguageModel)R('gemini-nano','unavailable in this WebView',0);"
            + "else R('gemini-nano',await LanguageModel.availability(),0);}"
            + "catch(e){R('gemini-nano','unavailable: '+e,0);}})()");
    }

    private void downloadWebModel(dev.g4f.android.LocalModels.Model model) {
        String id = model.id;
        if (model.engine == dev.g4f.android.LocalModels.Engine.CHROME_AI) {
            evalInChat("(async()=>{const R=(s)=>G4FModels.report('gemini-nano',s,0);"
                + "try{if(!self.LanguageModel){R('unavailable in this WebView');return;}"
                + "R('downloading');const s=await LanguageModel.create({monitor(m){"
                + "m.addEventListener('downloadprogress',e=>R('downloading '"
                + "+Math.round(e.loaded*100)+'%'));}});s.destroy();R('available');}"
                + "catch(e){R('error: '+e);}})()");
            return;
        }
        // WebGPU: load through the chat's own providers so weights land in
        // the same cache the chat uses (Bonsai via Transformers.js,
        // WebLLM via CreateMLCEngine).
        evalInChat("(async()=>{const R=(s,b)=>G4FModels.report('" + id + "',s,b||0);"
            + "try{R('downloading');"
            + "const mod=await import(location.origin+'/dist/js/client.js').catch(()=>null);"
            + "if('" + id + "'==='bonsai-1.7b'&&mod&&mod.Bonsai){"
            + "const b=new mod.Bonsai({progressCallback:p=>R('downloading '+(p.status||''))});"
            + "await b._getPipeline('1.7b');}"
            + "else{const webllm=await import('https://esm.run/@mlc-ai/web-llm');"
            + "await webllm.CreateMLCEngine('" + id + "',{initProgressCallback:"
            + "p=>R('downloading '+Math.round((p.progress||0)*100)+'%')});}"
            + "R('downloaded');}catch(e){R('error: '+e);}})()");
        toast("Downloading " + model.name + " in the chat WebView…");
    }

    private void deleteWebModel(dev.g4f.android.LocalModels.Model model) {
        evalInChat("(async()=>{try{for(const n of await caches.keys()){"
            + "const c=await caches.open(n);for(const req of await c.keys())"
            + "if(req.url.toLowerCase().includes('"
            + model.id.toLowerCase().split("-instruct")[0] + "'))await c.delete(req);}"
            + "G4FModels.report('" + model.id + "','not downloaded',0);}"
            + "catch(e){G4FModels.report('" + model.id + "','error: '+e,0);}})()");
    }

    // ── Sandbox app store ──────────────────────────────────────────────

    private void openStore() {
        if (service == null || !service.isReady()) {
            // Installed but provisioning/busy/failed must not read as
            // "not installed"; stateText names the actual blocker.
            toast(service == null ? "Container is starting" : service.stateText());
            return;
        }
        ensureStoreView();
        hideKeyboard();
        if (contentView != null) contentView.setVisibility(View.GONE);
        if (closeButton != null) closeButton.setVisibility(View.GONE);
        for (TerminalView view : terminals.values()) view.setVisibility(View.GONE);
        activeTerminal = null;
        storeView.setVisibility(View.VISIBLE);
        storeView.bringToFront();
        activeFixedTab = "store";
        styleTabs();
        if (storeView.getToolsCount() == 0) reloadStore();
    }

    private void ensureStoreView() {
        if (storeView != null) return;
        storeView = new StoreView(this, new StoreView.Listener() {
            @Override
            public void onInstall(String tool) {
                installStoreTool(tool);
            }

            @Override
            public void onOpenCommand(String command) {
                openBinCommand(command);
            }

            @Override
            public void onUpdateSystem() {
                confirmUpdateSystem();
            }
        });
        storeView.setVisibility(View.GONE);
        stage.addView(storeView, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT));
    }

    /** Ask the container for the current `sandbox-cli list` catalog. */
    private void reloadStore() {
        if (service == null) return;
        storeView.showLoading();
        service.listStoreTools(new ContainerService.StoreListCallback() {
            @Override
            public void onResult(String output) {
                if (storeView != null) storeView.showTools(output);
            }

            @Override
            public void onError(String message) {
                if (storeView != null) storeView.showError(message);
            }
        });
    }

    /** Show the install in its own terminal so the user sees every log line. */
    private void installStoreTool(String tool) {
        if (service == null) {
            toast("Container is starting");
            return;
        }
        try {
            int id = service.installStoreTool(tool);
            TerminalView view = terminals.get(id);
            if (view != null) showTerminal(view, true);
            toast("Installing " + tool + "…");
        } catch (IllegalStateException | IllegalArgumentException error) {
            toast(error.getMessage());
        }
    }

    /** Ask first: upgrading packages takes a while and uses mobile data. */
    private void confirmUpdateSystem() {
        new AlertDialog.Builder(this)
                .setTitle("Update system")
                .setMessage("Runs apt update, autoremove and upgrade (then autoremove again) "
                        + "in the Debian container. This can take several minutes and download "
                        + "a lot of data. g4f-go and gpt4free update with the app.")
                .setPositiveButton("Update", (dialog, which) -> updateSystem())
                .setNegativeButton("Cancel", null)
                .show();
    }

    /** Show the update in its own terminal so the user sees every log line. */
    private void updateSystem() {
        if (service == null) {
            toast("Container is starting");
            return;
        }
        try {
            int id = service.updateSystem();
            TerminalView view = terminals.get(id);
            if (view != null) showTerminal(view, true);
            toast("Updating the container…");
        } catch (IllegalStateException error) {
            toast(error.getMessage());
        }
    }

    /** Show a bundled /g4f-bin command in a terminal, ready to be run. */
    private void openBinCommand(String command) {
        if (service == null) {
            toast("Container is starting");
            return;
        }
        try {
            int id = service.openBinCommand(command);
            TerminalView view = terminals.get(id);
            if (view != null) showTerminal(view, true);
            toast(command + " is ready — add arguments, then press Enter");
        } catch (IllegalStateException | IllegalArgumentException error) {
            toast(error.getMessage());
        }
    }

    private boolean storeVisible() {
        return storeView != null && storeView.getVisibility() == View.VISIBLE;
    }

    private void hideStore() {
        if (storeView != null) storeView.setVisibility(View.GONE);
        if (modelsView != null) modelsView.setVisibility(View.GONE);
        activeFixedTab = null;
        if (activeTerminal == null && !terminals.isEmpty()) {
            activeTerminal = terminals.values().iterator().next();
            activeTerminal.setVisibility(View.VISIBLE);
        }
        styleTabs();
    }

    // ── Session tabs ───────────────────────────────────────────────────

    private void syncSessions() {
        if (service == null) return;
        Map<Integer, String> current = parseSessions(service.sessionList());
        List<Integer> removed = new ArrayList<>();
        for (Integer id : terminals.keySet()) {
            if (!current.containsKey(id)) removed.add(id);
        }
        for (Integer id : removed) removeTerminal(id);

        for (Map.Entry<Integer, String> entry : current.entrySet()) {
            int id = entry.getKey();
            String label = entry.getValue();
            // The desktop session only runs Xvnc/startxfce4 in the background.
            // Rendering its PTY would show the display server console instead of
            // the /desktop/ VNC page, so keep it out of the tab bar.
            if ("desktop".equals(label)) continue;
            if (!terminals.containsKey(id)) {
                TerminalView view = createTerminal(id, label);
                if (activeTerminal == null && activeFixedTab == null) {
                    showTerminal(view, false);
                }
            }
        }

        if (terminals.isEmpty() && !startingShell && !contentVisible()
                && !storeVisible() && service.stateText().startsWith("Ready")) {
            startingShell = true;
            try {
                service.newSession("shell");
            } catch (IllegalStateException error) {
                Log.i(TAG, "Shell not started yet: " + error.getMessage());
            } finally {
                startingShell = false;
            }
        }
        styleTabs();
        if (nativeFullscreen) {
            if (activeTerminal == null && !contentVisible()) setNativeFullscreen(false);
            else updateChromeVisibility();
        }
    }

    private TerminalView createTerminal(int id, String label) {
        TerminalView view = new TerminalView(this);
        view.setSession(id, terminalListener);
        if ("shell".equals(label)) view.showBanner();
        terminals.put(id, view);
        sessionLabels.put(id, label);
        stage.addView(view, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT));
        view.setVisibility(View.GONE);

        Button tab = tabButton(tabLabel(id, label), v -> selectSession(id));
        tabButtons.put(id, tab);
        int index = Math.max(0, tabBar.getChildCount() - 3);
        tabBar.addView(tab, index);
        return view;
    }

    private static String tabLabel(int id, String label) {
        if ("api".equals(label)) return "API";
        if ("setup".equals(label)) return "Setup";
        if ("desktop-setup".equals(label)) return "Desktop setup";
        if (label.startsWith("store-")) return label.substring(6);
        if (label.startsWith("bin-")) return label.substring(4);
        return label + " #" + id;
    }

    private void removeTerminal(int id) {
        TerminalView view = terminals.remove(id);
        sessionLabels.remove(id);
        if (view != null) {
            if (activeTerminal == view) activeTerminal = null;
            if (view.getParent() == stage) stage.removeView(view);
        }
        Button tab = tabButtons.remove(id);
        if (tab != null && tab.getParent() == tabBar) tabBar.removeView(tab);
    }

    private void selectSession(int id) {
        TerminalView view = terminals.get(id);
        if (view != null) showTerminal(view, true);
    }

    private void showTerminal(TerminalView view, boolean focus) {
        if (view == null) return;
        if (contentView != null) contentView.setVisibility(View.GONE);
        if (storeView != null) storeView.setVisibility(View.GONE);
        if (modelsView != null) modelsView.setVisibility(View.GONE);
        if (closeButton != null) closeButton.setVisibility(View.GONE);
        activeTerminal = view;
        activeFixedTab = null;
        for (TerminalView other : terminals.values()) {
            other.setVisibility(other == view ? View.VISIBLE : View.GONE);
        }
        styleTabs();
        applyModifiers(view);
        if (nativeFullscreen) updateChromeVisibility();
        if (focus) {
            view.requestFocus();
            InputMethodManager imm = (InputMethodManager) getSystemService(
                    Context.INPUT_METHOD_SERVICE);
            if (imm != null) imm.showSoftInput(view, InputMethodManager.SHOW_IMPLICIT);
        }
    }

    private void styleTabs() {
        for (Map.Entry<Integer, Button> entry : tabButtons.entrySet()) {
            boolean active = activeTerminal != null
                    && activeTerminal.sessionId() == entry.getKey();
            styleTab(entry.getValue(), active);
        }
        for (Map.Entry<String, Button> entry : fixedButtons.entrySet()) {
            boolean active = activeFixedTab != null && activeFixedTab.equals(entry.getKey());
            styleTab(entry.getValue(), active);
        }
        styleModifierButtons();
        scrollActiveTabIntoView();
    }

    private void styleTab(Button button, boolean active) {
        button.setTextColor(Color.parseColor(active ? "#ffffff" : "#c4f06c"));
        button.setBackgroundColor(Color.parseColor(active ? "#31402f" : "#00000000"));
    }

    private void scrollActiveTabIntoView() {
        if (tabScroller == null) return;
        View target = null;
        if (activeTerminal != null) target = tabButtons.get(activeTerminal.sessionId());
        if (target == null && activeFixedTab != null) target = fixedButtons.get(activeFixedTab);
        if (target == null) return;
        final View view = target;
        tabScroller.post(() -> tabScroller.smoothScrollTo(
                Math.max(0, view.getLeft() - 12), 0));
    }

    private static Map<Integer, String> parseSessions(String raw) {
        Map<Integer, String> result = new LinkedHashMap<>();
        if (raw == null || raw.isEmpty()) return result;
        for (String pair : raw.split(",")) {
            String[] parts = pair.split(":", 2);
            if (parts.length < 2) continue;
            try {
                result.put(Integer.parseInt(parts[0]), parts[1]);
            } catch (NumberFormatException ignored) {
                // Skip malformed entries instead of dropping the whole list.
            }
        }
        return result;
    }

    private boolean contentVisible() {
        return contentView != null && contentView.getVisibility() == View.VISIBLE;
    }

    // ── Clipboard ──────────────────────────────────────────────────────

    private void copyToClipboard(String text) {
        if (text == null || text.isEmpty()) return;
        ClipboardManager clipboard =
                (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
        if (clipboard != null) {
            clipboard.setPrimaryClip(ClipData.newPlainText("g4f terminal", text));
        }
        toast("Copied");
    }

    private void pasteClipboard(TerminalView view) {
        ClipboardManager clipboard =
                (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
        if (clipboard == null || !clipboard.hasPrimaryClip()) return;
        ClipData.Item item = clipboard.getPrimaryClip().getItemAt(0);
        CharSequence text = item == null ? null : item.coerceToText(this);
        if (text == null) return;
        String value = text.toString().replace("\r\n", "\r").replace('\n', '\r');
        view.sendText(value);
    }

    private void toast(String message) {
        runOnUiThread(() -> Toast.makeText(this, message, Toast.LENGTH_SHORT).show());
    }

    /** Start (or, after a confirmation, redo) the container install.
     *
     *  A second tap while the files are installing or the setup script is
     *  still downloading CPython used to reset the rootfs and start over,
     *  which looks exactly like provisioning that never finishes. Block that
     *  window and confirm every reinstall that deletes an existing container,
     *  also a broken one. */
    private void confirmInstall(final boolean withDesktop) {
        if (!bound || service == null) {
            Toast.makeText(this, "Container service is not ready yet", Toast.LENGTH_SHORT).show();
            return;
        }
        if (service.isBusy()) {
            Toast.makeText(this,
                    "Setup is still running — wait until it finishes (the setup tab shows progress)",
                    Toast.LENGTH_LONG).show();
            return;
        }
        if (service.hasContainer()) {
            new AlertDialog.Builder(this)
                    .setTitle("Reinstall container?")
                    .setMessage("This deletes the current Debian container, the g4f-go Python "
                            + "runtime, all installed packages and all files in it, then downloads "
                            + "and provisions everything again. It is not needed after an app "
                            + "update. Continue?")
                    .setNegativeButton("Cancel", null)
                    .setPositiveButton("Reinstall", (dialog, which) -> {
                        if (bound && service != null) service.install(withDesktop);
                    })
                    .show();
            return;
        }
        service.install(withDesktop);
    }

    /** WebView debugging master switch (manifest meta-data, same pattern as
     *  the Classic activity). Provider automation needs the DevTools socket. */
    private boolean isWebViewDebugEnabled() {
        try {
            android.content.pm.ApplicationInfo info = getPackageManager()
                    .getApplicationInfo(getPackageName(), PackageManager.GET_META_DATA);
            return info.metaData == null || info.metaData.getBoolean("WebViewDebug", true);
        } catch (Exception e) {
            return true;
        }
    }

    /** Create the content WebView (hidden) once, with the desktop and
     *  automation JS bridges installed. */
    private void ensureContentView() {
        if (contentView != null) return;
        contentView = new WebView(this);
        WebSettings settings = contentView.getSettings();
        settings.setJavaScriptEnabled(true);
        settings.setDomStorageEnabled(true);
        settings.setAllowFileAccess(true);
        settings.setMediaPlaybackRequiresUserGesture(false);
        // Chrome's user agent with the WebView's real Chrome version (WebGPU
        // detection reads it; a fixed Chrome/120 predates WebGPU on Android).
        settings.setUserAgentString(dev.g4f.android.WebGpuSupport.browserUserAgent(this));
        // Address bar below binds its client to keep the URL in sync.
        contentView.setWebChromeClient(new WebChromeClient() {
            @Override
            public void onShowCustomView(View view, CustomViewCallback callback) {
                showFullscreen(view, callback);
            }

            @Override
            public void onHideCustomView() {
                hideFullscreen();
            }

            @Override
            public boolean onShowFileChooser(WebView view, ValueCallback<Uri[]> callback,
                                             FileChooserParams params) {
                if (filePathCallback != null) {
                    filePathCallback.onReceiveValue(null);
                }
                filePathCallback = callback;
                cameraImageUri = null;

                try {
                    Intent fileIntent = params.createIntent();
                    String[] acceptTypes = params.getAcceptTypes();
                    boolean allowMultiple = params.getMode() == FileChooserParams.MODE_OPEN_MULTIPLE;
                    boolean wantsImages = acceptsImages(acceptTypes);
                    boolean wantsVideo = acceptsVideo(acceptTypes);
                    boolean wantsAudio = acceptsAudio(acceptTypes);
                    boolean wantsOnlyImages = wantsImages && !wantsVideo && !wantsAudio && !acceptsAll(acceptTypes);

                    if (allowMultiple && Build.VERSION.SDK_INT >= Build.VERSION_CODES.JELLY_BEAN_MR2) {
                        fileIntent.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
                    }

                    ArrayList<Intent> extraIntents = new ArrayList<>();
                    if (params.isCaptureEnabled() || wantsImages || wantsOnlyImages) {
                        Intent cameraIntent = createCameraIntent();
                        if (cameraIntent != null) extraIntents.add(cameraIntent);
                    }
                    if (wantsVideo && !wantsOnlyImages) {
                        Intent videoIntent = new Intent(MediaStore.ACTION_VIDEO_CAPTURE);
                        if (videoIntent.resolveActivity(getPackageManager()) != null) {
                            extraIntents.add(videoIntent);
                        }
                    }

                    Intent chooserIntent = new Intent(Intent.ACTION_CHOOSER);
                    chooserIntent.putExtra(Intent.EXTRA_INTENT, fileIntent);
                    if (!extraIntents.isEmpty()) {
                        chooserIntent.putExtra(Intent.EXTRA_INITIAL_INTENTS,
                                extraIntents.toArray(new Intent[0]));
                    }
                    CharSequence title = params.getTitle();
                    chooserIntent.putExtra(Intent.EXTRA_TITLE,
                            title != null && title.length() > 0 ? title
                                    : (wantsOnlyImages ? "Select or take a photo" : "Select a file"));
                    startActivityForResult(chooserIntent, FILE_CHOOSER_REQUEST);
                } catch (Exception e) {
                    filePathCallback = null;
                    cameraImageUri = null;
                    return false;
                }
                return true;
            }
        });
        contentView.addJavascriptInterface(new DesktopBridge(), "AndroidDesktop");
        contentView.addJavascriptInterface(new AutomationBridge(), "G4FAutomation");
        contentView.addJavascriptInterface(new ModelsBridge(), "G4FModels");
        // Native cake baking (credits) for WebViews without WebGPU.
        cakeHasher = new dev.g4f.android.hash.NativeHasher(contentView,
                "https://" + dev.g4f.android.LocalOrigin.HOST + "/chat",
                "http://127.0.0.1:" + dev.g4f.android.LocalOrigin.CONTAINER_PORT + "/chat");
        contentView.addJavascriptInterface(cakeHasher, dev.g4f.android.hash.NativeHasher.JS_NAME);
        contentView.setVisibility(View.GONE);
        FrameLayout.LayoutParams params = new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT);
        // Leave room for the address bar overlaying the top of the stage.
        params.topMargin = (int) (52 * getResources().getDisplayMetrics().density);
        stage.addView(contentView, params);

        // Address bar for the chat/content window (back/forward/reload/
        // URL/Go/close), replacing the old floating close button. Its
        // visibility follows the content view everywhere closeButton did.
        closeButton = new AddressBar(this, () -> hideContent());
        closeButton.bind(contentView, new WebViewClient() {
            private boolean probed;

            @Override
            public void onPageStarted(WebView view, String url, android.graphics.Bitmap favicon) {
                cakeHasher.onPage(url);
            }

            @Override
            public void onReceivedSslError(WebView view, android.webkit.SslErrorHandler handler,
                    android.net.http.SslError error) {
                // Accepts only the in-memory g4f.local certificate.
                dev.g4f.android.LocalOrigin.onReceivedSslError(handler, error);
            }

            @Override
            public void onPageFinished(WebView view, String url) {
                cakeHasher.onPage(url);
                // Check WebGPU once the container's chat UI is up.
                if (!probed && url != null && (url.startsWith("http://127.0.0.1:1337/chat")
                        || url.startsWith("https://" + dev.g4f.android.LocalOrigin.HOST + "/chat"))) {
                    probed = true;
                    dev.g4f.android.WebGpuSupport.probe(ContainerActivity.this, view);
                }
            }
        });
        FrameLayout.LayoutParams closeParams = new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.WRAP_CONTENT,
                Gravity.TOP);
        stage.addView(closeButton, closeParams);
        closeButton.setVisibility(View.GONE);
    }

    /** Keep a hidden control target alive for the container's CDPSession.
     *
     *  The page is loaded with a 127.0.0.1 base URL so CDPSession recognises
     *  it as the control page (see g4f.requests.cdp._is_control_page) and can
     *  call window.G4FAutomation over the DevTools socket. */
    private void prepareAutomationControlPage() {
        ensureContentView();
        if (contentView.getUrl() == null) {
            contentView.loadDataWithBaseURL("http://127.0.0.1:1337/",
                    "<!doctype html><html><body></body></html>",
                    "text/html", "utf-8", null);
        }
    }

    /** Open a page of the container's g4f API on https://g4f.local, the
     *  origin the classic chat uses too (shared login and cake credits).
     *  LocalOrigin tunnels to the container while it is healthy and falls
     *  back to the app's own server; old WebViews without the proxy
     *  override keep http://127.0.0.1. */
    private void openLocal(String path) {
        dev.g4f.android.LocalOrigin.invalidateUpstream();
        dev.g4f.android.LocalOrigin.start(dev.g4f.android.MainActivity.PORT, this::runOnUiThread, () ->
                openContent((dev.g4f.android.LocalOrigin.isActive()
                        ? "https://" + dev.g4f.android.LocalOrigin.HOST
                        : "http://127.0.0.1:" + dev.g4f.android.LocalOrigin.CONTAINER_PORT) + path));
    }

    private void openContent(String url) {
        ensureContentView();
        hideKeyboard();
        if (storeView != null) storeView.setVisibility(View.GONE);
        if (modelsView != null) modelsView.setVisibility(View.GONE);
        contentView.loadUrl(url);
        contentView.setVisibility(View.VISIBLE);
        contentView.bringToFront();
        if (closeButton != null) {
            closeButton.setVisibility(View.VISIBLE);
            closeButton.bringToFront();
        }
        activeTerminal = null;
        for (TerminalView view : terminals.values()) view.setVisibility(View.GONE);
        if (nativeFullscreen) updateChromeVisibility();
    }

    private void hideKeyboard() {
        View focus = getCurrentFocus();
        if (focus == null) return;
        InputMethodManager imm =
                (InputMethodManager) getSystemService(Context.INPUT_METHOD_SERVICE);
        if (imm != null) imm.hideSoftInputFromWindow(focus.getWindowToken(), 0);
    }

    // ── Automation WebViews (created through the JS bridge) ────────────

    private void createAutomationWebView(final String targetId, final String url) {
        runOnUiThread(() -> {
            if (automationWebViews.containsKey(targetId)) return;
            WebView aw = new WebView(this);
            WebSettings s = aw.getSettings();
            s.setJavaScriptEnabled(true);
            s.setDomStorageEnabled(true);
            s.setAllowFileAccess(true);
            s.setAllowContentAccess(true);
            if (contentView != null) {
                s.setUserAgentString(contentView.getSettings().getUserAgentString());
            }
            // Address bar below binds its client to keep the URL in sync.
            aw.setWebChromeClient(new WebChromeClient() {
                @Override
                public boolean onShowFileChooser(WebView view, ValueCallback<Uri[]> callback,
                                                 FileChooserParams params) {
                    if (filePathCallback != null) {
                        filePathCallback.onReceiveValue(null);
                    }
                    filePathCallback = callback;
                    cameraImageUri = null;
                    try {
                        Intent fileIntent = params.createIntent();
                        String[] acceptTypes = params.getAcceptTypes();
                        boolean allowMultiple = params.getMode() == FileChooserParams.MODE_OPEN_MULTIPLE;
                        boolean wantsImages = acceptsImages(acceptTypes);
                        boolean wantsVideo = acceptsVideo(acceptTypes);
                        boolean wantsAudio = acceptsAudio(acceptTypes);
                        boolean wantsOnlyImages = wantsImages && !wantsVideo && !wantsAudio && !acceptsAll(acceptTypes);
                        if (allowMultiple && Build.VERSION.SDK_INT >= Build.VERSION_CODES.JELLY_BEAN_MR2) {
                            fileIntent.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
                        }
                        ArrayList<Intent> extraIntents = new ArrayList<>();
                        if (params.isCaptureEnabled() || wantsImages || wantsOnlyImages) {
                            Intent cameraIntent = createCameraIntent();
                            if (cameraIntent != null) extraIntents.add(cameraIntent);
                        }
                        if (wantsVideo && !wantsOnlyImages) {
                            Intent videoIntent = new Intent(MediaStore.ACTION_VIDEO_CAPTURE);
                            if (videoIntent.resolveActivity(getPackageManager()) != null) extraIntents.add(videoIntent);
                        }
                        Intent chooserIntent = new Intent(Intent.ACTION_CHOOSER);
                        chooserIntent.putExtra(Intent.EXTRA_INTENT, fileIntent);
                        if (!extraIntents.isEmpty()) {
                            chooserIntent.putExtra(Intent.EXTRA_INITIAL_INTENTS, extraIntents.toArray(new Intent[0]));
                        }
                        CharSequence title = params.getTitle();
                        chooserIntent.putExtra(Intent.EXTRA_TITLE,
                                title != null && title.length() > 0 ? title
                                        : (wantsOnlyImages ? "Select or take a photo" : "Select a file"));
                        startActivityForResult(chooserIntent, FILE_CHOOSER_REQUEST);
                    } catch (Exception e) {
                        filePathCallback = null;
                        cameraImageUri = null;
                        return false;
                    }
                    return true;
                }
            });

            // Own browser window for processing: address bar
            // (back/forward/reload/URL/close) on top, WebView below it.
            // Background by default; the address bar matters when the
            // window is surfaced for a provider login, where the user must
            // see which site they are signing in to.
            LinearLayout container = new LinearLayout(this);
            container.setOrientation(LinearLayout.VERTICAL);
            container.setBackgroundColor(Color.parseColor("#101411"));
            AddressBar addressBar = new AddressBar(this,
                    () -> destroyAutomationWebView(targetId));
            addressBar.bind(aw);
            container.addView(addressBar, new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT));
            container.addView(aw, new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));

            automationWebViews.put(targetId, aw);
            automationWindows.put(targetId, container);
            if (automationRefCount == 0 && isWebViewDebugEnabled()) {
                WebView.setWebContentsDebuggingEnabled(true);
            }
            automationRefCount++;
            // Background window: first child = behind the stage UI,
            // INVISIBLE (not GONE, so it keeps full layout size and keeps
            // processing), not focusable, never brought to front.
            container.setVisibility(View.INVISIBLE);
            container.setFocusable(false);
            container.setDescendantFocusability(ViewGroup.FOCUS_BLOCK_DESCENDANTS);
            stage.addView(container, 0, new FrameLayout.LayoutParams(
                    FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT));
            aw.onResume();
            aw.loadUrl(url);
            Log.i("g4f-automation",
                    "container created background target " + targetId + " -> " + url);
        });
    }

    /** Surface an automation window for a user login — the only path
    *  that brings a processing target to front / gives it focus. */
    private void showAutomationWebView(final String targetId) {
        runOnUiThread(() -> {
            ViewGroup window = automationWindows.get(targetId);
            if (window == null) return;
            window.setDescendantFocusability(ViewGroup.FOCUS_AFTER_DESCENDANTS);
            window.setVisibility(View.VISIBLE);
            window.bringToFront();
        });
    }

    /** Send an automation window back to background processing. */
    private void hideAutomationWebView(final String targetId) {
        runOnUiThread(() -> {
            ViewGroup window = automationWindows.get(targetId);
            if (window == null) return;
            if (window.hasFocus()) window.clearFocus();
            window.setDescendantFocusability(ViewGroup.FOCUS_BLOCK_DESCENDANTS);
            window.setVisibility(View.INVISIBLE);
        });
    }

    private void destroyAutomationWebView(final String targetId) {
        runOnUiThread(() -> {
            WebView aw = automationWebViews.remove(targetId);
            automationWindows.remove(targetId);
            if (aw == null) return;
            automationRefCount = Math.max(0, automationRefCount - 1);
            if (automationRefCount == 0) {
                WebView.setWebContentsDebuggingEnabled(isWebViewDebugEnabled());
            }
            ViewGroup container = (ViewGroup) aw.getParent();
            if (container != null) stage.removeView(container);
            aw.destroy();
            Log.i("g4f-automation", "container destroyed target " + targetId
                    + " (" + automationRefCount + " remaining)");
        });
    }

    /** JS bridge used by the container's CDPSession via the DevTools socket. */
    public final class AutomationBridge {
        /** New CDP target in its own background window for processing:
        *  invisible, behind the UI, no focus steal. Returns its id. */
        @JavascriptInterface
        public String createTarget(final String url) {
            final String targetId = "auto-" + System.nanoTime();
            createAutomationWebView(targetId,
                    url != null && url.length() > 0 ? url : "about:blank");
            return targetId;
        }

        /** Surface a background target's window (e.g. for a login). */
        @JavascriptInterface
        public void showTarget(final String targetId) {
            if (targetId != null) showAutomationWebView(targetId);
        }

        /** Return a surfaced target to background processing. */
        @JavascriptInterface
        public void hideTarget(final String targetId) {
            if (targetId != null) hideAutomationWebView(targetId);
        }

        @JavascriptInterface
        public void closeTarget(final String targetId) {
            if (targetId != null) destroyAutomationWebView(targetId);
        }
    }

    /** WebView fullscreen custom view (used by noVNC's Full button). */
    private void showFullscreen(View view, WebChromeClient.CustomViewCallback callback) {
        if (fullscreenView != null) {
            callback.onCustomViewHidden();
            return;
        }
        fullscreenView = view;
        fullscreenCallback = callback;
        stage.addView(view, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT));
        contentView.setVisibility(View.GONE);
        if (closeButton != null) closeButton.setVisibility(View.GONE);
        setAppChromeVisible(false);
    }

    private void hideFullscreen() {
        if (fullscreenView == null) return;
        stage.removeView(fullscreenView);
        fullscreenView = null;
        if (fullscreenCallback != null) fullscreenCallback.onCustomViewHidden();
        fullscreenCallback = null;
        if (contentView != null) contentView.setVisibility(View.VISIBLE);
        if (closeButton != null) {
            // Address bar stays visible in the fullscreen chat window too.
            closeButton.setVisibility(View.VISIBLE);
            closeButton.bringToFront();
        }
        updateChromeVisibility();
    }

    private void setAppChromeVisible(boolean visible) {
        int flags = visible ? View.VISIBLE : View.GONE;
        statusText.setVisibility(flags);
        progressText.setVisibility(flags);
        if (actionChrome != null) actionChrome.setVisibility(flags);
        if (tabScroller != null) tabScroller.setVisibility(flags);
        if (keyRow != null) keyRow.setVisibility(flags);
    }

    /** Toggle immersive mode for the current chat/desktop page or shell. */
    private void toggleFullscreen() {
        if (nativeFullscreen) {
            setNativeFullscreen(false);
            return;
        }
        if (!contentVisible() && activeTerminal == null) {
            toast("Open Chat or a shell first");
            return;
        }
        setNativeFullscreen(true);
    }

    /** Apply the app chrome/immersive state for the current mode.
     *
     *  Chat, Home and Desktop use the whole stage, so every extra row is
     *  hidden. A fullscreen shell keeps its Termux-style key row: without it
     *  there would be no way to send Ctrl/Alt, arrows or Esc while the tab
     *  bar is gone. */
    private void updateChromeVisibility() {
        if (!nativeFullscreen) {
            setAppChromeVisible(true);
            return;
        }
        setAppChromeVisible(false);
        if (activeTerminal != null && !contentVisible() && keyRow != null) {
            keyRow.setVisibility(View.VISIBLE);
        }
    }

    /** Fallback for WebViews that block the HTML Fullscreen API in an iframe. */
    private void setNativeFullscreen(boolean enabled) {
        runOnUiThread(() -> {
            nativeFullscreen = enabled;
            int flags = enabled
                    ? View.SYSTEM_UI_FLAG_FULLSCREEN | View.SYSTEM_UI_FLAG_HIDE_NAVIGATION
                        | View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY
                    : 0;
            getWindow().getDecorView().setSystemUiVisibility(flags);
            updateChromeVisibility();
            if (closeButton != null) {
                // Full-window chat keeps its address bar; only the app
                // chrome rows around the stage are hidden.
                closeButton.setVisibility(contentVisible()
                        ? View.VISIBLE : View.GONE);
                if (contentVisible()) closeButton.bringToFront();
            }
            if (fullscreenExitButton != null) {
                fullscreenExitButton.setVisibility(enabled ? View.VISIBLE : View.GONE);
                if (enabled) fullscreenExitButton.bringToFront();
            }
        });
    }

    private final class DesktopBridge {
        @JavascriptInterface
        public void setFullscreen(String enabled) {
            setNativeFullscreen("true".equals(enabled));
        }
    }

    private void hideContent() {
        hideFullscreen();
        setNativeFullscreen(false);
        if (contentView != null) contentView.setVisibility(View.GONE);
        if (storeView != null) storeView.setVisibility(View.GONE);
        if (modelsView != null) modelsView.setVisibility(View.GONE);
        if (closeButton != null) closeButton.setVisibility(View.GONE);
        activeFixedTab = null;
        if (activeTerminal == null && !terminals.isEmpty()) {
            activeTerminal = terminals.values().iterator().next();
        }
        for (TerminalView view : terminals.values()) {
            view.setVisibility(view == activeTerminal ? View.VISIBLE : View.GONE);
        }
        styleTabs();
        if (activeTerminal != null) activeTerminal.requestFocus();
    }

    private Button button(String label, android.view.View.OnClickListener listener) {
        Button button = new Button(this);
        button.setText(label);
        button.setTextSize(12f);
        button.setAllCaps(false);
        button.setOnClickListener(listener);
        return button;
    }

    private void startAndBindService() {
        Intent intent = new Intent(this, ContainerService.class);
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            startForegroundService(intent);
        } else {
            startService(intent);
        }
        bindService(intent, connection, Context.BIND_AUTO_CREATE);
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        if (requestCode == FILE_CHOOSER_REQUEST) {
            Uri[] results = null;
            if (resultCode == RESULT_OK) {
                results = parseFileChooserResult(data);
                if ((results == null || results.length == 0) && cameraImageUri != null) {
                    results = new Uri[]{ cameraImageUri };
                }
            }
            if (filePathCallback != null) {
                filePathCallback.onReceiveValue(results);
                filePathCallback = null;
            }
            cameraImageUri = null;
        } else if (requestCode == DOWNLOADS_REQUEST) {
            showDownloadsState();
        } else {
            super.onActivityResult(requestCode, resultCode, data);
        }
    }

    private Uri[] parseFileChooserResult(Intent data) {
        if (data == null) return null;
        ClipData clip = data.getClipData();
        if (clip != null && clip.getItemCount() > 0) {
            ArrayList<Uri> uris = new ArrayList<>();
            for (int i = 0; i < clip.getItemCount(); i++) {
                Uri uri = clip.getItemAt(i).getUri();
                if (uri != null) uris.add(uri);
            }
            if (!uris.isEmpty()) return uris.toArray(new Uri[0]);
        }
        Uri uri = data.getData();
        if (uri != null) return new Uri[]{ uri };
        return null;
    }

    private Intent createCameraIntent() {
        Intent cameraIntent = new Intent(MediaStore.ACTION_IMAGE_CAPTURE);
        if (cameraIntent.resolveActivity(getPackageManager()) == null) return null;
        try {
            File imageFile = createCameraImageFile();
            cameraImageUri = FileProvider.getUriForFile(
                    this,
                    getPackageName() + ".fileprovider",
                    imageFile);
            cameraIntent.putExtra(MediaStore.EXTRA_OUTPUT, cameraImageUri);
            cameraIntent.addFlags(Intent.FLAG_GRANT_WRITE_URI_PERMISSION);
            cameraIntent.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
            return cameraIntent;
        } catch (Exception e) {
            cameraImageUri = null;
            return null;
        }
    }

    private File createCameraImageFile() throws IOException {
        File dir = new File(getCacheDir(), "camera");
        if (!dir.exists() && !dir.mkdirs()) {
            throw new IOException("Could not create camera capture directory");
        }
        String ts = new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date());
        return File.createTempFile("g4f_capture_" + ts + "_", ".jpg", dir);
    }

    private static boolean acceptsImages(String[] acceptTypes) { return acceptsType(acceptTypes, "image/"); }
    private static boolean acceptsVideo(String[] acceptTypes) { return acceptsType(acceptTypes, "video/"); }
    private static boolean acceptsAudio(String[] acceptTypes) { return acceptsType(acceptTypes, "audio/"); }

    private static boolean acceptsAll(String[] acceptTypes) {
        if (acceptTypes == null || acceptTypes.length == 0) return true;
        for (String type : acceptTypes) {
            if (type == null) continue;
            String t = type.trim();
            if (t.isEmpty() || "*/*".equals(t)) return true;
        }
        return false;
    }

    private static boolean acceptsType(String[] acceptTypes, String prefix) {
        if (acceptTypes == null) return false;
        for (String type : acceptTypes) {
            if (type == null) continue;
            String t = type.trim().toLowerCase(Locale.US);
            if (t.startsWith(prefix)) return true;
        }
        return false;
    }

    @Override
    public void onBackPressed() {
        if (fullscreenView != null) {
            hideFullscreen();
            return;
        }
        if (nativeFullscreen) {
            setNativeFullscreen(false);
            return;
        }
        if (contentVisible()) {
            hideContent();
            return;
        }
        if (storeVisible()) {
            hideStore();
            return;
        }
        super.onBackPressed();
    }

    @Override
    protected void onPause() {
        super.onPause();
        if (cakeHasher != null) cakeHasher.setPaused(true);
    }

    @Override
    protected void onDestroy() {
        if (cakeHasher != null) cakeHasher.destroy();
        if (bound) {
            if (service != null) service.unregisterListener(serviceListener);
            unbindService(connection);
            bound = false;
        }
        for (WebView aw : automationWebViews.values()) {
            ViewGroup container = (ViewGroup) aw.getParent();
            if (container != null && container.getParent() instanceof ViewGroup) {
                ((ViewGroup) container.getParent()).removeView(container);
            }
            aw.destroy();
        }
        automationWebViews.clear();
        automationRefCount = 0;
        if (contentView != null) contentView.destroy();
        super.onDestroy();
    }
}
