package dev.g4f.android;

import android.content.Context;
import android.content.SharedPreferences;
import android.content.pm.PackageInfo;
import android.os.Build;
import android.os.Handler;
import android.os.Looper;
import android.util.Log;
import android.webkit.WebView;
import android.widget.Toast;

import androidx.webkit.WebViewCompat;

/**
 * WebGPU for the local-inference providers of the chat UI (WebLLM,
 * Transformers.js, Bonsai), which need {@code navigator.gpu} and an adapter.
 *
 * <p>Android WebView exposes WebGPU on its own (there is no setting to turn
 * it on) when the device runs Android 12+, has a supported GPU and an
 * up-to-date Android System WebView (121+), and the page is a secure context
 * (https or http://127.0.0.1, which the chat uses). What the app can do:
 * <ul>
 *   <li>report the real Chrome version: the old fixed "Chrome/120" user
 *       agent is below the WebGPU requirement (121), so code that checks it
 *       treats the device as unsupported ({@link #browserUserAgent});</li>
 *   <li>tell the user why WebGPU is missing when they can fix it, i.e. an
 *       outdated WebView ({@link #probe}).</li>
 * </ul>
 */
public final class WebGpuSupport {
    private static final String TAG = "g4f-webgpu";
    /** First WebView/Chrome milestone with WebGPU on Android. */
    static final int MIN_WEBVIEW_MAJOR = 121;
    /** WebGPU on Android needs Android 12 (API 31). */
    static final int MIN_SDK = 31;
    private static final String PREFS = "g4f_webgpu";
    private static final String HINT_SHOWN_FOR = "hint_shown_for_webview";

    /** Started in the page; the result is read back by polling (no JS bridge,
     *  so pages opened from the address bar gain no new interface). */
    private static final String PROBE_JS =
        "(function(){"
        + "if(window.__g4fWebGpu)return;"
        + "if(!window.isSecureContext){window.__g4fWebGpu='insecure-context';return;}"
        + "if(!navigator.gpu){window.__g4fWebGpu='no-navigator-gpu';return;}"
        + "window.__g4fWebGpu='pending';"
        + "navigator.gpu.requestAdapter().then(function(a){"
        + "window.__g4fWebGpu=a?'available':'no-adapter';"
        + "},function(e){window.__g4fWebGpu='error: '+e;});"
        + "})()";
    private static final String RESULT_JS = "window.__g4fWebGpu||''";

    private WebGpuSupport() {}

    /**
     * A user agent in Chrome for Android's reduced format, with the real
     * Chrome major version of the installed WebView. Chrome itself sends
     * "Android 10; K" on every device, so this matches real Chrome, carries
     * no WebView markers ({@code ; wv}, {@code Version/4.0}) that some
     * sign-in pages reject, and exposes no device model or build.
     */
    public static String browserUserAgent(Context context) {
        int major = webViewMajorVersion(context);
        if (major <= 0) major = MIN_WEBVIEW_MAJOR;
        return "Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 "
            + "(KHTML, like Gecko) Chrome/" + major + ".0.0.0 Mobile Safari/537.36";
    }

    /** Major version of the installed WebView provider, or 0 if unknown. */
    public static int webViewMajorVersion(Context context) {
        PackageInfo info = WebViewCompat.getCurrentWebViewPackage(context);
        if (info == null || info.versionName == null) return 0;
        try {
            return Integer.parseInt(info.versionName.split("\\.", 2)[0]);
        } catch (NumberFormatException e) {
            return 0;
        }
    }

    /** Why this device can't have WebGPU, or null if nothing known rules it out. */
    public static String unsupportedReason(Context context) {
        if (Build.VERSION.SDK_INT < MIN_SDK) {
            return "WebGPU needs Android 12 or newer";
        }
        int major = webViewMajorVersion(context);
        if (major > 0 && major < MIN_WEBVIEW_MAJOR) {
            return "WebGPU needs Android System WebView " + MIN_WEBVIEW_MAJOR
                + " or newer (installed: " + major + "). Update it in the Play Store.";
        }
        return null;
    }

    /**
     * Check WebGPU in the page loaded in {@code view} and log the result.
     * When it is missing because the WebView is outdated, show a one-time
     * hint (once per installed WebView version) since the user can fix that.
     */
    public static void probe(Context context, WebView view) {
        view.evaluateJavascript(PROBE_JS, null);
        poll(context.getApplicationContext(), view, 0);
    }

    private static void poll(Context context, WebView view, int attempt) {
        new Handler(Looper.getMainLooper()).postDelayed(() ->
            view.evaluateJavascript(RESULT_JS, value -> {
                String status = value == null ? "" : value.replace("\"", "");
                if ((status.isEmpty() || status.equals("pending")) && attempt < 10) {
                    poll(context, view, attempt + 1);
                    return;
                }
                report(context, status.isEmpty() ? "timeout" : status);
            }), 500);
    }

    private static void report(Context context, String status) {
        String reason = unsupportedReason(context);
        Log.i(TAG, "WebGPU: " + status + " (Android API " + Build.VERSION.SDK_INT
            + ", WebView " + webViewMajorVersion(context) + ")"
            + (reason != null ? " - " + reason : ""));
        if (status.equals("available") || reason == null
                || Build.VERSION.SDK_INT < MIN_SDK) {
            return; // nothing the user can change
        }
        SharedPreferences prefs = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE);
        int major = webViewMajorVersion(context);
        if (prefs.getInt(HINT_SHOWN_FOR, -1) == major) return;
        prefs.edit().putInt(HINT_SHOWN_FOR, major).apply();
        Toast.makeText(context, reason, Toast.LENGTH_LONG).show();
    }
}
