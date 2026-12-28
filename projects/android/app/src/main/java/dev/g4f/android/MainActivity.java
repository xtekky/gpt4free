package dev.g4f.android;

import android.Manifest;
import android.app.Activity;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.provider.MediaStore;
import android.webkit.JavascriptInterface;
import android.net.http.SslError;
import android.webkit.PermissionRequest;
import android.webkit.SslErrorHandler;
import android.webkit.ValueCallback;
import android.webkit.WebChromeClient;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.webkit.WebBackForwardList;
import android.webkit.WebSettings;
import android.view.Gravity;
import android.view.KeyEvent;
import android.view.View;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.LinearLayout;

import androidx.core.content.FileProvider;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

import org.json.JSONObject;

import com.chaquo.python.Python;
import com.chaquo.python.android.AndroidPlatform;

public class MainActivity extends Activity {

    private WebView webView;

    private dev.g4f.android.hash.NativeHasher cakeHasher;
    private FrameLayout rootLayout;
    private ExecutorService executor;
    // Text from a selection menu, Share sheet or opened link, queued until the
    // chat UI has finished loading and its extension bridge is listening.
    private String pendingPrompt;
    // Files from a Share sheet, as the script that attaches them.
    private String pendingFiles;
    private SharedFiles sharedFiles;
    private boolean chatLoaded;
    // The app's own Python server. Not 1337: that is the container's g4f
    // API (LocalOrigin.CONTAINER_PORT), and both run side by side; 1338 is
    // the mobile MCP server. https://g4f.local serves whichever is healthy.
    public static final int PORT = 1339;
    /** Set when the launcher (ContainerActivity) handed over because the
     *  container is unavailable: this activity then runs the update check. */
    public static final String EXTRA_FROM_LAUNCHER = "dev.g4f.android.FROM_LAUNCHER";
    // Startup wait budget for the embedded server, and the per-request read
    // timeout (the first request may fetch the UI from the CDN).
    private static final long STARTUP_TIMEOUT_MS = 120_000L;
    private static final int READ_TIMEOUT_MS = 30_000;
    private static final String APP_DIR = "app";
    // v9: bundled g4f package updated with the mobile MCP bridge. Bump also
    // cleans the stale extraction.
    private static final String EXTRACTION_VERSION = "10";

    // File chooser (image / file upload from the chat UI)
    private static final int FILE_CHOOSER_REQUEST = 1001;
    private ValueCallback<Uri[]> filePathCallback;
    private Uri cameraImageUri;

    // Mic / camera permissions (audio recording, camera capture)
    private static final int WEB_PERMISSION_REQUEST = 1002;
    private static final int MOBILE_MCP_CAMERA_REQUEST = 1003;
    private PermissionRequest pendingWebPermissionRequest;
    private static final String[] NEEDED_PERMISSIONS = {
        Manifest.permission.RECORD_AUDIO, Manifest.permission.CAMERA
    };

    // ── Automation WebViews (CDP targets) ─────────────────────────────
    // Dedicated WebViews created on demand for provider browser automation.
    // Each one is its own "page" target on the app's WebView DevTools
    // socket, in its own background window: attached (so it keeps a real
    // layout size and keeps processing) but INVISIBLE behind the chat UI,
    // never brought to front and never given focus, so CDP processing does
    // not steal the screen from the chat. showTarget() surfaces the window
    // (address bar + close button) only when a login needs the user.
    // WebView debugging is enabled while at least one automation target
    // exists — and disabled again when the last one is closed.
    private final Map<String, WebView> automationWebViews = new LinkedHashMap<>();
    private final Map<String, ViewGroup> automationWindows = new LinkedHashMap<>();
    private int automationRefCount = 0;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        sharedFiles = new SharedFiles(this);
        // Not again when Android recreates the activity or the user returns
        // from the recent apps: the share was already handled then.
        if (savedInstanceState == null && (getIntent().getFlags()
                & Intent.FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY) == 0) {
            handleIncomingIntent(getIntent());
        }
        if (getIntent().getBooleanExtra(EXTRA_FROM_LAUNCHER, false)) {
            // At most once a day, silently offer a newer GitHub release APK.
            AppUpdater.checkOnLaunch(this);
        }

        executor = Executors.newFixedThreadPool(2);
        if (checkSelfPermission(Manifest.permission.CAMERA)
                != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[] { Manifest.permission.CAMERA },
                    MOBILE_MCP_CAMERA_REQUEST);
        }

        if (!Python.isStarted()) {
            Python.start(new AndroidPlatform(getApplicationContext()));
        }

        webView = new WebView(this);
        // WebView remote debugging is enabled only while automation targets
        // exist (see createAutomationWebView) and disabled again when the
        // last one is closed. The DevTools socket (@webview_devtools_remote_)
        // is exposed on demand for the embedded Python CDPSession.
        WebSettings ws = webView.getSettings();
        ws.setJavaScriptEnabled(true);
        ws.setDomStorageEnabled(true);
        ws.setDatabaseEnabled(true);
        ws.setAllowFileAccess(true);
        ws.setAllowContentAccess(true);
        ws.setMediaPlaybackRequiresUserGesture(false);
        ws.setJavaScriptCanOpenWindowsAutomatically(true);
        ws.setCacheMode(WebSettings.LOAD_DEFAULT);
        // Chrome's user agent with the WebView's real Chrome version (WebGPU
        // detection reads it; a fixed Chrome/120 predates WebGPU on Android).
        ws.setUserAgentString(WebGpuSupport.browserUserAgent(this));

        // WebView debugging master switch (manifest meta-data, like
        // cordova-plugin-debuggable-webview): exposes the DevTools socket
        // (@webview_devtools_remote_<pid>) for provider automation. Release
        // builds can set android:value="false" to keep the socket off.
        WebView.setWebContentsDebuggingEnabled(isWebViewDebugEnabled());

        webView.addJavascriptInterface(new ClipboardBridge(), "AndroidClipboard");
        webView.addJavascriptInterface(new AutomationBridge(), "G4FAutomation");
        webView.addJavascriptInterface(sharedFiles, SharedFiles.JS_NAME);
        // Native cake baking (credits) for WebViews without WebGPU.
        cakeHasher = new dev.g4f.android.hash.NativeHasher(webView,
                "https://" + LocalOrigin.HOST + "/chat", "https://127.0.0.1:" + PORT + "/chat");
        webView.addJavascriptInterface(cakeHasher, dev.g4f.android.hash.NativeHasher.JS_NAME);
        WebViewClient chatClient = new WebViewClient() {
            @Override
            public void onPageStarted(WebView view, String url, android.graphics.Bitmap favicon) {
                if (view == webView) cakeHasher.onPage(url);
            }

            @Override
            public void onReceivedSslError(WebView view, SslErrorHandler handler, SslError error) {
                // Accepts only the in-memory g4f.local certificate.
                LocalOrigin.onReceivedSslError(handler, error);
            }

            @Override
            public void onPageFinished(WebView view, String url) {
                if (view == webView) cakeHasher.onPage(url);
                // Patch navigator.clipboard to use the native bridge (reliable
                // read+write in WebView, no permission quirks)
                view.evaluateJavascript(CLIPBOARD_PATCH_JS, null);
                // A prompt from the phone's selection menu has to wait until
                // the chat page (and its message listener) is ready.
                if (view == webView && url != null && url.startsWith(chatUrl())) {
                    if (!chatLoaded) {
                        WebGpuSupport.probe(MainActivity.this, view);
                    }
                    chatLoaded = true;
                    if (pendingPrompt != null) {
                        String prompt = pendingPrompt;
                        pendingPrompt = null;
                        askChat(prompt);
                    }
                    if (pendingFiles != null) {
                        String script = pendingFiles;
                        pendingFiles = null;
                        view.evaluateJavascript(script, null);
                    }
                }
                // Once the real chat UI is up, drop the native splash/error
                // pages (data: URLs) from the back history so navigating back
                // never shows the loading screen again.
                if (url != null && url.startsWith("http")) {
                    WebBackForwardList history = view.copyBackForwardList();
                    int idx = history.getCurrentIndex();
                    if (idx > 0) {
                        String prevUrl = history.getItemAtIndex(idx - 1).getUrl();
                        if (prevUrl != null && prevUrl.startsWith("data:")) {
                            view.clearHistory();
                        }
                    }
                }
            }
        };
        webView.setWebChromeClient(new WebChromeClient() {
            @Override
            public boolean onShowFileChooser(WebView view, ValueCallback<Uri[]> callback,
                                             FileChooserParams params) {
                if (filePathCallback != null) {
                    filePathCallback.onReceiveValue(null);
                }
                filePathCallback = callback;
                cameraImageUri = null;

                Intent chooserIntent;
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
                        if (cameraIntent != null) {
                            extraIntents.add(cameraIntent);
                        }
                    }
                    // Also offer camcorder when video is requested.
                    if (wantsVideo && !wantsOnlyImages) {
                        Intent videoIntent = new Intent(MediaStore.ACTION_VIDEO_CAPTURE);
                        if (videoIntent.resolveActivity(getPackageManager()) != null) {
                            extraIntents.add(videoIntent);
                        }
                    }

                    chooserIntent = new Intent(Intent.ACTION_CHOOSER);
                    chooserIntent.putExtra(Intent.EXTRA_INTENT, fileIntent);
                    if (!extraIntents.isEmpty()) {
                        chooserIntent.putExtra(Intent.EXTRA_INITIAL_INTENTS,
                                extraIntents.toArray(new Intent[0]));
                    }
                    // Give the chooser a sensible title.
                    CharSequence title = params.getTitle();
                    chooserIntent.putExtra(Intent.EXTRA_TITLE,
                            title != null && title.length() > 0 ? title
                                    : (wantsOnlyImages ? "Select or take a photo" : "Select a file"));
                } catch (Exception e) {
                    filePathCallback = null;
                    cameraImageUri = null;
                    return false;
                }

                try {
                    startActivityForResult(chooserIntent, FILE_CHOOSER_REQUEST);
                } catch (Exception e) {
                    filePathCallback = null;
                    cameraImageUri = null;
                    return false;
                }
                return true;
            }

            @Override
            public void onPermissionRequest(final PermissionRequest request) {
                // Must run on UI thread; grant mic/camera to the WebView after app-level check
                runOnUiThread(() -> {
                    pendingWebPermissionRequest = request;
                    requestPermissions(NEEDED_PERMISSIONS, WEB_PERMISSION_REQUEST);
                });
            }
        });

        rootLayout = new FrameLayout(this);
        // Address bar above the chat window (back/forward/reload/URL/Go),
        // like the automation browser windows. Automation windows are
        // added to rootLayout later, behind this container (background
        // processing; see createAutomationWebView).
        LinearLayout chatContainer = new LinearLayout(this);
        chatContainer.setOrientation(LinearLayout.VERTICAL);
        chatContainer.setBackgroundColor(Color.parseColor("#101411"));
        AddressBar addressBar = new AddressBar(this, null);
        addressBar.bind(webView, chatClient);
        chatContainer.addView(addressBar, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT));
        chatContainer.addView(webView, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));
        rootLayout.addView(chatContainer, new FrameLayout.LayoutParams(
            FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT));
        setContentView(rootLayout);

        // Lime boot splash (styled after g4f.dev/index.html) shown in the
        // WebView while the Python server starts, instead of a white screen.
        webView.setBackgroundColor(Color.parseColor("#101411"));
        showSplash();
        startServer();
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        setIntent(intent);
        handleIncomingIntent(intent);
    }

    /** Accept prompts from other apps: the system text selection menu
     *  ("Ask G4F"), Chrome's Share sheet (ACTION_SEND), and "Open with G4F
     *  Chat" for links (ACTION_VIEW). The chat UI exposes the same
     *  g4f-ext:ask bridge that the browser extension uses for quick actions.
     *  Shared files are attached instead, with the text as a draft. */
    private void handleIncomingIntent(Intent intent) {
        if (intent == null) return;
        String action = intent.getAction();
        List<Uri> files = SharedFiles.fromIntent(this, intent);
        if (!files.isEmpty()) {
            CharSequence text = intent.getCharSequenceExtra(Intent.EXTRA_TEXT);
            attachFiles(files, text == null ? "" : text.toString().trim());
            return;
        }
        String prompt = null;
        if (Intent.ACTION_PROCESS_TEXT.equals(action)) {
            CharSequence selected = intent.getCharSequenceExtra(Intent.EXTRA_PROCESS_TEXT);
            if (selected != null) prompt = selected.toString();
        } else if (Intent.ACTION_SEND.equals(action)) {
            CharSequence shared = intent.getCharSequenceExtra(Intent.EXTRA_TEXT);
            if (shared != null) prompt = shared.toString();
        } else if (Intent.ACTION_VIEW.equals(action)) {
            Uri uri = intent.getData();
            if (uri != null) prompt = uri.toString();
        }
        if (prompt == null) return;
        prompt = prompt.trim();
        if (prompt.isEmpty()) return;
        if (chatLoaded && webView != null) {
            askChat(prompt);
        } else {
            pendingPrompt = prompt;
        }
    }

    private void attachFiles(List<Uri> files, String text) {
        // Not the executor: the server and its startup check occupy it.
        new Thread(() -> {
            String script = sharedFiles.script(files, text);
            runOnUiThread(() -> {
                String url = webView == null ? null : webView.getUrl();
                if (chatLoaded && url != null && url.startsWith(chatUrl())) {
                    webView.evaluateJavascript(script, null);
                } else {
                    pendingFiles = script;
                    // The user browsed away from the chat.
                    if (chatLoaded && webView != null) webView.loadUrl(chatUrl());
                }
            });
        }, "g4f-share").start();
    }

    /** Hand a prompt to the chat UI once its message listener is registered. */
    private void askChat(String prompt) {
        webView.evaluateJavascript("window.postMessage({type:'g4f-ext:ask', prompt:"
                + JSONObject.quote(prompt) + "}, location.origin);", null);
    }

    private static final String CLIPBOARD_PATCH_JS =
        "(function() {" +
        "  if (window.__g4fClipboardPatched) return;" +
        "  window.__g4fClipboardPatched = true;" +
        "  var bridge = window.AndroidClipboard;" +
        "  if (!bridge) return;" +
        "  if (!navigator.clipboard) navigator.clipboard = {};" +
        "  navigator.clipboard.writeText = function(text) {" +
        "    try { bridge.copy(String(text == null ? '' : text)); } catch (e) {}" +
        "    return Promise.resolve();" +
        "  };" +
        "  navigator.clipboard.readText = function() {" +
        "    var v = '';" +
        "    try { v = bridge.paste() || ''; } catch (e) {}" +
        "    return Promise.resolve(v);" +
        "  };" +
        "  console.log('[g4f-clipboard] bridge ready');" +
        "})();";

    /** Native clipboard access exposed to JavaScript as window.AndroidClipboard. */
    class ClipboardBridge {
        @JavascriptInterface
        public void copy(String text) {
            ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
            if (cm != null) {
                cm.setPrimaryClip(ClipData.newPlainText("text", text));
            }
        }

        @JavascriptInterface
        public String paste() {
            ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
            if (cm == null || cm.getPrimaryClip() == null) return "";
            ClipData.Item item = cm.getPrimaryClip().getItemAt(0);
            CharSequence t = item == null ? null : item.getText();
            return t == null ? "" : t.toString();
        }
    }

    private File appDir() {
        return new File(getFilesDir(), APP_DIR);
    }

    /** WebView debugging master switch, read from the {@code WebViewDebug}
    *  manifest meta-data (cordova-plugin-debuggable-webview pattern).
    *  Defaults to true — provider automation (CDPSession) needs the
    *  DevTools socket; set android:value="false" to hard-disable it. */
    private boolean isWebViewDebugEnabled() {
        try {
            android.content.pm.ApplicationInfo info = getPackageManager()
                .getApplicationInfo(getPackageName(), PackageManager.GET_META_DATA);
            return info.metaData == null || info.metaData.getBoolean("WebViewDebug", true);
        } catch (Exception e) {
            return true;
        }
    }

    // ── Automation WebView management (called from the JS bridge) ──────

    /** Create an automation WebView in its own background window and start
    *  loading {@code url}. It appears as its own CDP target on the app's
    *  DevTools socket. The window stays INVISIBLE behind the chat UI and
    *  never takes focus while processing; {@link #showAutomationWebView}
    *  surfaces it for logins. WebView debugging is enabled while any
    *  automation target exists. Runs on the UI thread. */
    private void createAutomationWebView(final String targetId, final String url) {
        runOnUiThread(() -> {
            if (automationWebViews.containsKey(targetId)) return;
            WebView aw = new WebView(this);
            WebSettings s = aw.getSettings();
            s.setJavaScriptEnabled(true);
            s.setDomStorageEnabled(true);
            s.setAllowFileAccess(true);
            s.setAllowContentAccess(true);
            s.setUserAgentString(webView.getSettings().getUserAgentString());
            // Address bar below binds its client to keep the URL in sync.
            aw.setWebChromeClient(new WebChromeClient() {
                @Override
                public boolean onShowFileChooser(WebView view, ValueCallback<Uri[]> callback,
                                                 FileChooserParams params) {
                    // Reuse the main activity file chooser flow.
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
            // Background by default — see below.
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
            // Background window: first child = behind the chat UI, INVISIBLE
            // (not GONE, so it keeps full layout size and keeps processing),
            // not focusable and never brought to front — no focus steal.
            container.setVisibility(View.INVISIBLE);
            container.setFocusable(false);
            container.setDescendantFocusability(ViewGroup.FOCUS_BLOCK_DESCENDANTS);
            rootLayout.addView(container, 0, new FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT));
            aw.onResume();
            aw.loadUrl(url);
            android.util.Log.i("g4f-automation",
                "created background target " + targetId + " -> " + url);
        });
    }

    /** Surface an automation window for a user login. This is the only
    *  path that brings a processing target to front / gives it focus. */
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

    /** Destroy the automation WebView for {@code targetId} (via close button
    *  or the Python bridge). When the last one is gone, WebView debugging is
    *  disabled again. Runs on the UI thread. */
    private void destroyAutomationWebView(final String targetId) {
        runOnUiThread(() -> {
            WebView aw = automationWebViews.remove(targetId);
            automationWindows.remove(targetId);
            if (aw != null) {
                automationRefCount = Math.max(0, automationRefCount - 1);
                if (automationRefCount == 0) {
                    // Restore the manifest-configured state instead of
                    // forcing the DevTools socket off.
                    WebView.setWebContentsDebuggingEnabled(isWebViewDebugEnabled());
                }
                ViewGroup container = (ViewGroup) aw.getParent();
                if (container != null && container.getParent() instanceof ViewGroup) {
                    ((ViewGroup) container.getParent()).removeView(container);
                }
                aw.destroy();
                android.util.Log.i("g4f-automation", "destroyed target " + targetId
                    + " (" + automationRefCount + " remaining)");
            }
        });
    }

    /** JS bridge: lets the embedded Python server create/close automation
    *  WebViews from the chat UI (window.G4FAutomation.*). */
    class AutomationBridge {
        /** Create a new automation WebView (a new CDP target) in its own
        *  background window for processing — invisible, behind the chat,
        *  no focus steal. Returns a unique target id for show/hide/close. */
        @JavascriptInterface
        public String createTarget(final String url) {
            final String targetId = "auto-" + System.nanoTime();
            createAutomationWebView(targetId, url != null && url.length() > 0 ? url : "about:blank");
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

        /** Close a previously created automation WebView by target id. */
        @JavascriptInterface
        public void closeTarget(final String targetId) {
            if (targetId != null) destroyAutomationWebView(targetId);
        }
    }

    /** Recursively copy APK assets under assetPath into target. */
    private void extractAssets(String assetPath, File target) throws IOException {
        String[] entries = getAssets().list(assetPath);
        if (entries == null || entries.length == 0) {
            File outFile = new File(target, fileName(assetPath));
            outFile.getParentFile().mkdirs();
            InputStream in = getAssets().open(assetPath);
            OutputStream out = new FileOutputStream(outFile);
            byte[] buf = new byte[65536];
            int n;
            while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
            out.close();
            in.close();
            return;
        }
        File sub = new File(target, fileName(assetPath));
        sub.mkdirs();
        for (String entry : entries) {
            extractAssets(assetPath + "/" + entry, sub);
        }
    }

    private static String fileName(String path) {
        int idx = path.lastIndexOf('/');
        return idx >= 0 ? path.substring(idx + 1) : path;
    }

    private static void deleteRecursive(File file) {
        if (file.isDirectory()) {
            File[] children = file.listFiles();
            if (children != null) {
                for (File child : children) deleteRecursive(child);
            }
        }
        file.delete();
    }

    private void startServer() {
        // Splash is already up (shown once in onCreate); showError() replaces
        // it on failure and loadChatWhenReady() swaps in the chat UI on success.

        // Thread 1: extract assets + start the Python server (blocks forever in app.run)
        executor.execute(() -> {
            try {
                File root = appDir();
                File markerV = new File(root, ".extracted-" + EXTRACTION_VERSION);
                if (!markerV.exists()) {
                    // Clean slate: remove stale files from previous extraction versions
                    deleteRecursive(root);
                    root.mkdirs();
                    extractAssets("g4f", root);
                    markerV.createNewFile();
                }

                Python py = Python.getInstance();
                // Version comes from the git tag via -PappVersionName / G4F_VERSION
                // (see app/build.gradle); null lets bootstrap.py use its fallback.
                String versionName;
                try {
                    versionName = getPackageManager()
                        .getPackageInfo(getPackageName(), 0).versionName;
                } catch (Exception e) {
                    versionName = null;
                }
                // The server speaks only TLS, with the g4f.local certificate.
                File[] tls = LocalOrigin.writeServerCertificate(new File(getFilesDir(), "tls"));
                py.getModule("bootstrap").callAttr(
                    "main", root.getAbsolutePath(), PORT, versionName,
                    tls[0].getAbsolutePath(), tls[1].getAbsolutePath());
            } catch (Exception e) {
                e.printStackTrace();
                // loadChatWhenReady() stops waiting and opens g4f.local
                // (the container's server, when it runs) instead.
                serverError = "Server failed to start: " + e;
            }
        });

        // Thread 2: poll until the server answers, then load the WebView
        loadChatWhenReady();
    }

    /** URL of the chat UI: https://g4f.local/chat/ once the local
     *  origin is active (see LocalOrigin), else https://127.0.0.1. */
    private String chatUrl() {
        return LocalOrigin.baseUrl(PORT) + "/chat/";
    }

    /** Readiness probe: always the plain server (Java's HTTP client
     *  does not go through the WebView proxy override). */
    private static String probeUrl() {
        return "https://127.0.0.1:" + PORT + "/chat/";
    }

    /** Set when the Python server could not start (see startServer). */
    private volatile String serverError;

    private void loadChatWhenReady() {
        executor.execute(() -> {
            // Poll the page the WebView is actually going to show. Polling
            // "/" used to succeed once and then return HTTP 500 on every
            // later launch (cached page path), which left the splash screen
            // spinning until the timeout expired.
            String url = probeUrl();
            long deadline = System.currentTimeMillis() + STARTUP_TIMEOUT_MS;
            String lastError = "no response yet";
            boolean up = false;
            int serverErrors = 0;
            while (System.currentTimeMillis() < deadline) {
                if (serverError != null) {
                    lastError = serverError;
                    break;
                }
                java.net.HttpURLConnection c = null;
                boolean retry = true;
                try {
                    c = LocalOrigin.openLoopback(url);
                    c.setInstanceFollowRedirects(true);
                    c.setConnectTimeout(2000);
                    // The first request may download the chat UI from the
                    // CDN, so give the server time before declaring failure.
                    c.setReadTimeout(READ_TIMEOUT_MS);
                    int code = c.getResponseCode();
                    if (code == 200) {
                        up = true;
                        break;
                    }
                    lastError = "HTTP " + code + " for " + url;
                    // A 5xx may be a transient upstream/CDN hiccup, so retry
                    // a few times. 4xx means the page is really gone.
                    if (code < 500) {
                        retry = false;
                    } else if (++serverErrors >= 3) {
                        retry = false;
                    }
                } catch (java.net.SocketTimeoutException e) {
                    lastError = "timed out waiting for " + url;
                } catch (Exception e) {
                    lastError = String.valueOf(e);
                } finally {
                    if (c != null) c.disconnect();
                }
                if (!retry) break;
                try {
                    Thread.sleep(1000);
                } catch (InterruptedException e) {
                    lastError = "interrupted";
                    break;
                }
            }
            final boolean ok = up;
            final String detail = lastError;
            android.util.Log.i("g4f-bootstrap", "startup " + (ok ? "ready" : "failed: " + detail));
            runOnUiThread(() -> {
                if (ok) {
                    // Serve the chat as https://g4f.local (secure
                    // context, own hostname); falls back to
                    // http://127.0.0.1 where WebView lacks the proxy
                    // override.
                    LocalOrigin.start(PORT, MainActivity.this::runOnUiThread,
                            () -> webView.loadUrl(chatUrl()));
                } else {
                    // The classic server failed: open https://g4f.local
                    // anyway. It reaches the container's g4f API when that
                    // runs; only without the local origin show the error.
                    android.util.Log.w("g4f-bootstrap", "classic server failed, opening https://"
                            + LocalOrigin.HOST + ": " + detail);
                    LocalOrigin.start(PORT, MainActivity.this::runOnUiThread, () -> {
                        if (LocalOrigin.isActive()) {
                            webView.loadUrl(chatUrl());
                        } else {
                            showError("The g4f server is not serving " + url
                                + "\n\n" + detail
                                + "\n\nCheck logcat for [g4f-bootstrap] and [g4f-server].");
                        }
                    });
                }
            });
        });
    }

    /** Lime boot splash styled after the g4f.dev/index.html theme
    *  (#c4f06c on #101411, pulsing dot). Replaced when the chat UI loads
    *  or by showError() on failure. Self-contained: no external resources. */
    private void showSplash() {
        runOnUiThread(() -> webView.loadDataWithBaseURL(null,
            "<!DOCTYPE html><html><head>"
            + "<meta name='viewport' content='width=device-width,initial-scale=1'>"
            + "<style>"
            + "*{margin:0;padding:0;box-sizing:border-box}"
            + "html,body{height:100%}"
            + "body{background:#101411;color:#f5f4ed;font-family:monospace;"
            + "display:flex;align-items:center;justify-content:center;overflow:hidden}"
            + ".wrap{text-align:center}"
            + ".logo{font-size:64px;font-weight:900;letter-spacing:6px}"
            + ".logo span{color:#c4f06c;text-shadow:0 0 24px rgba(196,240,108,.6)}"
            + ".dot{width:10px;height:10px;background:#c4f06c;border-radius:50%;"
            + "display:inline-block;margin:28px auto 18px;"
            + "animation:pulse 2s ease infinite;box-shadow:0 0 12px rgba(196,240,108,.7)}"
            + "@keyframes pulse{0%,100%{opacity:1;box-shadow:0 0 0 0 rgba(196,240,108,.7)}"
            + "50%{opacity:.6;box-shadow:0 0 0 14px rgba(196,240,108,0)}}"
            + ".status{color:#a7afa4;font-size:13px;letter-spacing:2px;text-transform:uppercase}"
            + ".bar{width:180px;height:2px;background:#344138;margin:22px auto 0;"
            + "border-radius:2px;overflow:hidden}"
            + ".bar i{display:block;height:100%;width:40%;background:#c4f06c;"
            + "border-radius:2px;animation:slide 1.2s ease-in-out infinite}"
            + "@keyframes slide{0%{transform:translateX(-100%)}100%{transform:translateX(350%)}}"
            + "</style></head><body>"
            + "<div class='wrap'><div class='logo'>G4<span>F</span></div>"
            + "<div class='dot'></div>"
            + "<div class='status'>Starting AI engine</div>"
            + "<div class='bar'><i></i></div></div>"
            + "</body></html>",
            "text/html", "utf-8", null));
    }

    private void showError(final String message) {
        // loadData() treats '#' as a fragment and truncates the HTML there,
        // which renders a blank white page instead of the error. Use
        // loadDataWithBaseURL() and percent-encode the payload instead.
        runOnUiThread(() -> webView.loadDataWithBaseURL(null,
            "<html><body style='background:#18181b;color:#ef4444;"
            + "font-family:monospace;padding:24px;white-space:pre-wrap'>"
            + message.replace("<", "&lt;") + "</body></html>",
            "text/html", "utf-8", null));
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, android.content.Intent data) {
        if (requestCode == FILE_CHOOSER_REQUEST) {
            Uri[] results = null;
            if (resultCode == RESULT_OK) {
                results = parseFileChooserResult(data);
                // Camera capture: the camera app writes to cameraImageUri and may
                // return no data URI. Use the pre-created URI when no result was parsed.
                if ((results == null || results.length == 0) && cameraImageUri != null) {
                    results = new Uri[]{ cameraImageUri };
                }
            }
            if (filePathCallback != null) {
                filePathCallback.onReceiveValue(results);
                filePathCallback = null;
            }
            cameraImageUri = null;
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

    private static boolean acceptsImages(String[] acceptTypes) {
        return acceptsType(acceptTypes, "image/");
    }

    private static boolean acceptsVideo(String[] acceptTypes) {
        return acceptsType(acceptTypes, "video/");
    }

    private static boolean acceptsAudio(String[] acceptTypes) {
        return acceptsType(acceptTypes, "audio/");
    }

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
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        if (requestCode == WEB_PERMISSION_REQUEST && pendingWebPermissionRequest != null) {
            if (grantResults.length > 0 && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
                pendingWebPermissionRequest.grant(pendingWebPermissionRequest.getResources());
            } else {
                pendingWebPermissionRequest.deny();
            }
            pendingWebPermissionRequest = null;
        } else {
            super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        }
    }

    @Override
    protected void onPause() {
        super.onPause();
        if (cakeHasher != null) cakeHasher.setPaused(true);
    }

    @Override
    protected void onResume() {
        super.onResume();
        // Picks up a downloaded update after "install unknown apps" is granted.
        AppUpdater.onResume(this);
        if (cakeHasher != null) cakeHasher.setPaused(false);
    }

    @Override
    protected void onDestroy() {
        if (cakeHasher != null) cakeHasher.destroy();
        if (executor != null) executor.shutdown();
        // Tear down any leftover automation WebViews
        for (WebView aw : automationWebViews.values()) {
            aw.destroy();
        }
        automationWebViews.clear();
        automationWindows.clear();
        automationRefCount = 0;
        super.onDestroy();
    }

    @Override
    public boolean onKeyDown(int keyCode, KeyEvent event) {
        if (keyCode == KeyEvent.KEYCODE_BACK) {
            // Back closes the most recently surfaced automation window
            // first. Background processing targets are invisible, so back
            // must keep navigating the chat instead of killing them.
            String lastVisibleId = null;
            for (Map.Entry<String, ViewGroup> e : automationWindows.entrySet()) {
                if (e.getValue().getVisibility() == View.VISIBLE) {
                    lastVisibleId = e.getKey();
                }
            }
            if (lastVisibleId != null) {
                destroyAutomationWebView(lastVisibleId);
                return true;
            }
            if (webView != null && webView.canGoBack()) {
                // Skip native splash/error pages (data: URLs) in the back
                // history so back never lands on the loading screen.
                WebBackForwardList history = webView.copyBackForwardList();
                int idx = history.getCurrentIndex();
                int target = idx - 1;
                while (target >= 0) {
                    String u = history.getItemAtIndex(target).getUrl();
                    if (u == null || !u.startsWith("data:")) break;
                    target--;
                }
                if (target >= 0) {
                    webView.goBackOrForward(target - idx);
                } else {
                    // Nothing but the splash behind us: act like the root
                    moveTaskToBack(true);
                }
                return true;
            }
        }
        return super.onKeyDown(keyCode, event);
    }
}
