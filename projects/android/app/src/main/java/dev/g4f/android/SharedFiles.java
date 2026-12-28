package dev.g4f.android;

import android.content.ClipData;
import android.content.ContentResolver;
import android.content.Context;
import android.content.Intent;
import android.database.Cursor;
import android.net.Uri;
import android.provider.OpenableColumns;
import android.util.Base64;
import android.util.Log;
import android.webkit.JavascriptInterface;

import java.io.IOException;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

/** Files another app shared with the chat (ACTION_SEND / SEND_MULTIPLE).
 *
 *  The chat page reads them in chunks through this JavaScript interface and
 *  attaches them like files picked with the paperclip. Every frame of the
 *  WebView can see the interface, so a share is only readable with its random
 *  token, which {@link #script} hands to the chat page alone. */
public final class SharedFiles {

    public static final String JS_NAME = "G4FSharedFiles";
    private static final String TAG = "g4f-share";
    /** Each file is held in the page's memory before the upload. */
    static final long MAX_BYTES = 100L * 1024 * 1024;
    /** A multiple of 3, so every chunk but the last has no Base64 padding. */
    private static final int CHUNK = 3 * 256 * 1024;

    private static final class Entry {
        final Uri uri;
        InputStream in;
        long read;

        Entry(Uri uri) {
            this.uri = uri;
        }
    }

    private final Context context;
    private final Map<String, List<Entry>> shares = new HashMap<>();

    public SharedFiles(Context context) {
        this.context = context;
    }

    /** The files of a share intent; empty for a plain text share. */
    public static List<Uri> fromIntent(Context context, Intent intent) {
        List<Uri> result = new ArrayList<>();
        String action = intent.getAction();
        if (!Intent.ACTION_SEND.equals(action) && !Intent.ACTION_SEND_MULTIPLE.equals(action)) {
            return result;
        }
        try {
            if (Intent.ACTION_SEND_MULTIPLE.equals(action)) {
                List<Uri> uris = intent.getParcelableArrayListExtra(Intent.EXTRA_STREAM);
                if (uris != null) for (Uri uri : uris) add(context, result, uri);
            } else {
                add(context, result, (Uri) intent.getParcelableExtra(Intent.EXTRA_STREAM));
            }
            ClipData clip = intent.getClipData();
            if (result.isEmpty() && clip != null) {
                for (int i = 0; i < clip.getItemCount(); i++) {
                    add(context, result, clip.getItemAt(i).getUri());
                }
            }
        } catch (RuntimeException error) {
            // Extras come from another app and can be anything.
            Log.w(TAG, "Unreadable share", error);
        }
        return result;
    }

    /** Only other apps' content: a file: link or our own provider would let
     *  them make this app upload its private files. */
    private static void add(Context context, List<Uri> result, Uri uri) {
        if (uri == null || !ContentResolver.SCHEME_CONTENT.equals(uri.getScheme())) return;
        String authority = uri.getAuthority();
        if (authority == null) return;
        // "user@authority" addresses the same provider.
        authority = authority.substring(authority.lastIndexOf('@') + 1);
        if (authority.startsWith(context.getPackageName() + ".")) return;
        if (!result.contains(uri)) result.add(uri);
    }

    /** JavaScript that attaches the files in the chat page. Asks the sharing
     *  app for the names, so call it off the main thread. */
    public String script(List<Uri> uris, String text) {
        JSONArray files = new JSONArray();
        List<Entry> entries = new ArrayList<>();
        try {
            for (Uri uri : uris) {
                JSONObject file = new JSONObject();
                file.put("name", name(uri));
                String type = null;
                try {
                    type = context.getContentResolver().getType(uri);
                } catch (RuntimeException ignored) {
                    // The upload works without a type.
                }
                file.put("type", type == null ? "" : type);
                files.put(file);
                entries.add(new Entry(uri));
            }
            String token = UUID.randomUUID().toString();
            synchronized (shares) {
                shares.put(token, entries);
            }
            JSONObject share = new JSONObject();
            share.put("token", token);
            share.put("files", files);
            share.put("text", text == null ? "" : text);
            // U+2028/2029 end a line in JavaScript of older WebViews.
            return SCRIPT.replace("__SHARE__", share.toString()
                    .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"));
        } catch (JSONException impossible) {
            throw new IllegalStateException(impossible);
        }
    }

    private String name(Uri uri) {
        String name = null;
        try (Cursor cursor = context.getContentResolver().query(uri,
                new String[] { OpenableColumns.DISPLAY_NAME }, null, null, null)) {
            if (cursor != null && cursor.moveToFirst()) name = cursor.getString(0);
        } catch (RuntimeException ignored) {
            // Fall back to the link.
        }
        if (name == null || name.isEmpty()) name = uri.getLastPathSegment();
        if (name == null) name = "";
        name = name.substring(name.lastIndexOf('/') + 1);
        return name.isEmpty() ? "shared-file" : name;
    }

    /** Next chunk of a file as Base64, "" at its end, "!reason" on failure. */
    @JavascriptInterface
    public String read(String token, int index) {
        Entry entry;
        synchronized (shares) {
            List<Entry> entries = shares.get(token);
            if (entries == null || index < 0 || index >= entries.size()) return "!unknown file";
            entry = entries.get(index);
        }
        try {
            if (entry.in == null) {
                entry.in = context.getContentResolver().openInputStream(entry.uri);
                if (entry.in == null) return "!the file cannot be opened";
            }
            byte[] buffer = new byte[CHUNK];
            int length = 0;
            while (length < CHUNK) {
                int count = entry.in.read(buffer, length, CHUNK - length);
                if (count < 0) break;
                length += count;
            }
            entry.read += length;
            if (entry.read > MAX_BYTES) {
                close(entry);
                return "!larger than " + (MAX_BYTES >> 20) + " MB";
            }
            if (length == 0) {
                close(entry);
                return "";
            }
            return Base64.encodeToString(buffer, 0, length, Base64.NO_WRAP);
        } catch (IOException | RuntimeException error) {
            Log.w(TAG, "Cannot read a shared file", error);
            close(entry);
            return "!the sharing app no longer allows reading it";
        }
    }

    /** The page is done with a share. */
    @JavascriptInterface
    public void done(String token) {
        List<Entry> entries;
        synchronized (shares) {
            entries = shares.remove(token);
        }
        if (entries != null) for (Entry entry : entries) close(entry);
    }

    private static void close(Entry entry) {
        try {
            if (entry.in != null) entry.in.close();
        } catch (IOException ignored) {
            // Nothing left to do with it.
        }
    }

    // The page's file input imports settings and cookies when the first file is
    // a .json or .har. That must stay something the user does in the chat, so
    // another file goes first, or the first one gets ".txt" added.
    private static final String SCRIPT = "(async (share) => {\n"
            + "  const bridge = window." + JS_NAME + ";\n"
            + "  const wait = (ms) => new Promise((done) => setTimeout(done, ms));\n"
            + "  const problems = [];\n"
            + "  try {\n"
            + "    const input = () => document.getElementById('file');\n"
            // Both are set after the page has attached its file handler.
            + "    const ready = () => input() && window.connectToSSE && window.handle_ask;\n"
            + "    for (let i = 0; i < 150 && !ready(); i++) await wait(200);\n"
            + "    if (!ready()) throw new Error('the chat did not load');\n"
            + "    const files = [];\n"
            + "    for (const [index, file] of share.files.entries()) {\n"
            + "      const parts = [];\n"
            + "      let chunk;\n"
            + "      while ((chunk = bridge.read(share.token, index)) && chunk[0] !== '!') {\n"
            + "        parts.push(Uint8Array.from(atob(chunk), (c) => c.charCodeAt(0)));\n"
            + "        await wait(0);\n"
            + "      }\n"
            + "      if (chunk) problems.push(file.name + ': ' + chunk.slice(1));\n"
            + "      else files.push(new File(parts, file.name, {type: file.type}));\n"
            + "    }\n"
            + "    const imports = (file) => /^(json|har)$/i.test(file.name.split('.').pop());\n"
            + "    files.sort((a, b) => imports(a) - imports(b));\n"
            + "    if (files.length && imports(files[0])) {\n"
            + "      files[0] = new File([files[0]], files[0].name + '.txt', {type: 'text/plain'});\n"
            + "    }\n"
            + "    if (files.length) {\n"
            + "      const transfer = new DataTransfer();\n"
            + "      for (const file of files) transfer.items.add(file);\n"
            + "      input().files = transfer.files;\n"
            + "      input().dispatchEvent(new Event('change', {bubbles: true}));\n"
            + "    }\n"
            // A draft, not a message: the user decides what to ask.
            + "    const draft = document.getElementById('userInput');\n"
            + "    if (share.text && draft && !draft.value) {\n"
            + "      draft.value = share.text;\n"
            + "      draft.dispatchEvent(new Event('input', {bubbles: true}));\n"
            + "    }\n"
            + "  } catch (error) {\n"
            + "    problems.push(String(error.message || error));\n"
            + "  } finally {\n"
            + "    bridge.done(share.token);\n"
            + "  }\n"
            + "  if (problems.length) alert('Could not attach: ' + problems.join(', '));\n"
            + "})(__SHARE__);";
}
