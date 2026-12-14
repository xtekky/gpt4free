package dev.g4f.android;

import android.content.Context;
import android.graphics.Color;
import android.net.Uri;
import android.text.InputType;
import android.view.Gravity;
import android.view.inputmethod.EditorInfo;
import android.view.inputmethod.InputMethodManager;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;

/**
 * Address bar for the in-app browser windows (chat, classic and
 * automation): back, forward,
 * reload, an editable URL field and a close button.
 *
 * <p>These windows are where provider logins happen (e.g. "login with
 * Google" for Gemini), so the user needs to see which site they are on,
 * navigate manually when a flow gets stuck, and get back to the start page
 * without closing the window. The field follows navigation (redirects,
 * history) but never overwrites text while the user is editing it.
 */
public final class AddressBar extends LinearLayout {

    private final EditText urlField;
    private WebView webView;

    public AddressBar(Context context, Runnable onClose) {
        super(context);
        setOrientation(HORIZONTAL);
        setGravity(Gravity.CENTER_VERTICAL);
        setBackgroundColor(Color.parseColor("#181d19"));
        int pad = dp(4);
        setPadding(pad, pad, pad, pad);

        addView(navButton("‹", "Back", v -> {
            if (webView != null && webView.canGoBack()) webView.goBack();
        }));
        addView(navButton("›", "Forward", v -> {
            if (webView != null && webView.canGoForward()) webView.goForward();
        }));
        addView(navButton("↻", "Reload", v -> {
            if (webView != null) webView.reload();
        }));

        urlField = new EditText(context);
        urlField.setSingleLine(true);
        urlField.setHint("Enter address or search");
        urlField.setTextColor(Color.parseColor("#d6dad3"));
        urlField.setHintTextColor(Color.parseColor("#8b9a8c"));
        urlField.setBackgroundColor(Color.parseColor("#101411"));
        urlField.setTextSize(13f);
        urlField.setPadding(dp(10), dp(6), dp(10), dp(6));
        urlField.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_URI);
        urlField.setImeOptions(EditorInfo.IME_ACTION_GO);
        urlField.setSelectAllOnFocus(true);
        urlField.setOnEditorActionListener((view, actionId, event) -> {
            if (actionId == EditorInfo.IME_ACTION_GO
                    || actionId == EditorInfo.IME_ACTION_DONE) {
                navigate();
                return true;
            }
            return false;
        });
        LayoutParams urlParams = new LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f);
        urlParams.setMargins(dp(4), 0, dp(4), 0);
        addView(urlField, urlParams);

        addView(navButton("Go", "Go", v -> navigate()));
        if (onClose != null) {
            addView(navButton("✕", "Close", v -> onClose.run()));
        }
    }

    /**
     * Bind to a WebView: installs a client that keeps the URL field in sync
     * with navigation. Call instead of {@code webView.setWebViewClient(...)}
     * with a plain client; a custom client can be wrapped via
     * {@link #bind(WebView, WebViewClient)}.
     */
    public void bind(WebView view) {
        bind(view, null);
    }

    public void bind(WebView view, WebViewClient delegate) {
        webView = view;
        view.setWebViewClient(new WebViewClient() {
            @Override
            public void onPageStarted(WebView v, String url, android.graphics.Bitmap favicon) {
                showUrl(url);
                if (delegate != null) delegate.onPageStarted(v, url, favicon);
            }

            @Override
            public void onPageFinished(WebView v, String url) {
                showUrl(url);
                if (delegate != null) delegate.onPageFinished(v, url);
            }

            @Override
            public void doUpdateVisitedHistory(WebView v, String url, boolean isReload) {
                showUrl(url);
                if (delegate != null) delegate.doUpdateVisitedHistory(v, url, isReload);
            }

            @Override
            public boolean shouldOverrideUrlLoading(WebView v, android.webkit.WebResourceRequest request) {
                return delegate != null && delegate.shouldOverrideUrlLoading(v, request);
            }

            @Override
            public void onReceivedSslError(WebView v, android.webkit.SslErrorHandler handler,
                                           android.net.http.SslError error) {
                if (delegate != null) {
                    delegate.onReceivedSslError(v, handler, error);
                } else {
                    handler.cancel();
                }
            }
        });
        showUrl(view.getUrl());
    }

    /** Show {@code url} unless the user is currently editing the field. */
    public void showUrl(String url) {
        if (url == null || url.startsWith("data:") || urlField.hasFocus()) {
            return;
        }
        if (!url.equals(urlField.getText().toString())) {
            urlField.setText(url);
            urlField.setSelection(urlField.getText().length());
        }
    }

    private void navigate() {
        if (webView == null) {
            return;
        }
        String target = normalize(urlField.getText().toString());
        if (target == null) {
            return;
        }
        urlField.clearFocus();
        InputMethodManager imm = (InputMethodManager)
                getContext().getSystemService(Context.INPUT_METHOD_SERVICE);
        if (imm != null) {
            imm.hideSoftInputFromWindow(urlField.getWindowToken(), 0);
        }
        webView.loadUrl(target);
    }

    /**
     * Turn typed text into a loadable URL: full URLs pass through, bare
     * hostnames get https://, anything else becomes a Google search.
     * Only http/https/about are loadable from the address bar.
     */
    static String normalize(String input) {
        if (input == null) {
            return null;
        }
        String text = input.trim();
        if (text.isEmpty()) {
            return null;
        }
        if (text.startsWith("about:")) {
            return text;
        }
        String lower = text.toLowerCase(java.util.Locale.US);
        if (lower.startsWith("http://") || lower.startsWith("https://")) {
            return text;
        }
        if (lower.contains("://")) {
            // javascript:, file:, intent:, … are not address-bar navigations.
            return null;
        }
        boolean looksLikeHost = !text.contains(" ")
                && (text.contains(".") || text.startsWith("localhost"));
        if (looksLikeHost) {
            boolean local = text.startsWith("localhost")
                    || text.startsWith("127.") || text.startsWith("[::1]");
            return (local ? "http://" : "https://") + text;
        }
        return "https://www.google.com/search?q=" + Uri.encode(text);
    }

    private Button navButton(String label, String description, OnClickListener listener) {
        Button button = new Button(getContext());
        button.setText(label);
        button.setContentDescription(description);
        button.setTextSize(13f);
        button.setAllCaps(false);
        button.setMinWidth(0);
        button.setMinimumWidth(0);
        button.setPadding(dp(10), dp(4), dp(10), dp(4));
        button.setTextColor(Color.parseColor("#c4f06c"));
        button.setBackgroundColor(Color.TRANSPARENT);
        button.setOnClickListener(listener);
        return button;
    }

    private int dp(int value) {
        return (int) (value * getResources().getDisplayMetrics().density + 0.5f);
    }
}
