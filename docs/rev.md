# Gemini web: reverse code from GemChat

From GemChat by AnonDrop (Android, `io.anondrop.gemchat`), shared for G4F.
Only the parts that talk to Gemini's web backend are in here. No app code and no sign-in code.

## Files

| File | What it is |
|---|---|
| `bridge.js` | Runs inside the signed-in `gemini.google.com/app` page (GemChat loads it into a WebView) and calls the page's own endpoints with `fetch`, so cookies and tokens are simply there. Chat stream, media reading, history read-back, RPC helper, Gems. |
| `Transfer.java` | Plain Java without Android classes. Uploads (two ways), picture download, and a media download that waits while Gemini is still generating. Cookies come in through the small `Cookies` interface. |

`bridge.js` reports to an object named `GemBridge`. Any object with these methods works:
`onUpdate(id, text, thoughts)`, `onMeta(id, metaJson)`, `onImages(id, urlsJson)`, `onMedia(id, mediaJson)`, `onState(id, state, busy)`, `onRaw(id, text)`, `onAlive(id)`, `onDone(id)`, `onError(id, message)`, `onGem(id, gemId, error)`.

Entry points on `window.__gc`: `probe()`, `send(id, prompt, metaJson, model, gemId, temporary, files, wide)`, `recover(id, cid, rid, tries, gapMs)`, `rpc(rpcid, payload)`, `saveGem(id, gemId, name, prompt)`, `stop(id)`, `rotate()`.
`model` is ignored: GemChat sends no model selection. `wide` is set for song and video requests: it turns on a fallback scan for media links in unknown fields and hands the raw stream to `onRaw` when nothing playable was found.

`onMedia` gets a list of `{k: "web", u, a, s}` (picture url, alt text, source page), `{k: "video", u, t}` (file, thumbnail) and `{k: "audio", u, t, v}` (mp3, cover, mp4 version).

## How far each part is proven

Please read this before porting anything.

**Works on a real phone (it is the app's normal chat)**
- `send`: request, stream framing, answer text.
- `[45] = 1` for temporary chats: GemChat sends it by default and gets normal answers.

**In the app, without a separate confirmation on record**
- Thoughts, follow-up turns with the stored ids, the error code names.
- Generated images (field 7), both uploads, the picture download.

**Never run against the live service**
- Web images (field 1), video and GIF (field 59), music (field 86), the sparse form of `[12]`, the fallback scan.
- `recover` (history read-back) and the media download with its 206 wait.

The test account's generation limit was used up when this was written. These positions were taken as facts from gemini-webapi 2.1.1 and have not been seen in a live answer here. They pass tests with made-up sample data only, so treat them as a starting point.

**Not called by the app any more**
- `saveGem`, and the Gem id in `send`.

## What g4f 9.2.2 does not seem to have

Compared with `g4f/Provider/needs_auth/Gemini.py` in the 9.2.2 release on PyPI. G4F's request is newer than the one here (97 slots, model in `[79]`, first-turn flag in `[96]`), so on the request side only two slots are of interest:

- `[45] = 1` for a temporary chat and `[19] = gemId` for a Gem.

On the answer side:

- Web images, video/GIF and music, including the sparse form of `[12]`. G4F reads generated images at `[12][7][0]` by position only.
- Card text at `[22][0]`.
- The completion state `[8][0]`, and reading a late answer back from the history.

For files:

- A media download that treats 206 as "not generated yet".
- A cookie-based resumable upload on `push.clients6.google.com` and a one-request form upload.

## Notes

Paths are 0-based indexes into the JSON arrays.

**Page values** (`WIZ_global_data`): `SNlM0e` is `at`, `cfb2h` is `bl`, `FdrFJe` is `f.sid`, `TuX5cc` is `hl`, `qKIAYe` is the `Push-ID`, `Ylro7b` is `X-Client-Pctx`.

**Chat request.** `POST /_/BardChatUi/data/assistant.lamda.BardFrontendService/StreamGenerate` with query `hl`, `_reqid`, `rt=c`, `bl`, `f.sid`; form body `at` and `f.req = [null, JSON(inner)]`; headers `X-Same-Domain: 1` and `x-goog-ext-525005358-jspb: [uuid, 1]`. `inner` has 81 slots:

```
[0]  [prompt, 0, null, files or null, null, null, 0]
[1]  [hl]
[2]  [cid, rid, rcid, null, null, null, null, null, null, context]
[6]  [1]      [7]  1      [10] 1      [11] 0      [17] [[0]]   [18] 0
[19] gemId (optional)
[27] 1        [30] [4]    [41] [1]
[45] 1 (temporary chat, optional)
[53] 0        [59] uuid   [61] []     [68] 1      [79] 1       [80] 1
```

An attachment in `files` is `[[reference, 1], name]`. GemChat falls back to `[[reference], name]` when Gemini rejects the first form.

**Stream.** After `)]}'` come frames of `<length>` and a JSON list of parts. `part[2]` is a JSON string, called `pj` here. An error code sits at `part[5][2][0][1][0]`.
`pj[1]` holds the ids (cid, rid), `pj[25]` the context string for the next turn, `pj[4][0]` the candidate:

```
[0]        rcid
[1][0]     text
[22][0]    text, when [1][0] is only a card_content link
[37][0][0] thoughts
[8][0]     state, 2 = finished
[12]       rich block
```

Lines like `http://googleusercontent.com/<kind>/<n>` in the text are placeholders for the rich block and are removed.

**Rich block `[12]`.** Field N is at index N or, in the sparse form, in the last element (an object) under the key `N+1`.

```
1   web images: per item [0][0][0] url, [0][4] alt
    ([7][0] as title and [1][0][0] as source page are assumptions of this code)
6   progress mark while Gemini is still working
7   generated images: [0] is the list, per item [0][3][3] url
59  video or GIF: [0][0][0][0][7] = [thumbnail, video]
86  music: [0][1][7] = [cover, mp3], [1][1][7] = [cover, mp4]
```

**Late answers.** When the stream ends with state 1, the finished answer is read from the history: batchexecute `hNvQHb` with `[cid, 3, null, 1, [1], [4], null, 1]`. Turns are at `[0]`; per turn `[0][1]` is the rid and `[3][0][0]` the candidate in the stream layout. GemChat does not try this for temporary chats.

**Downloads.** GET with the Google cookies and `Referer: https://gemini.google.com/`. Pictures: append `=s2048-rj` for the full size. Media: follow redirects by hand; a small `text/plain` answer that holds a URL is one more hop; `206` means not generated yet, so ask again (gemini-webapi waits 10 seconds between tries; the site's own download code retries a failed download every 8 seconds, up to 15 times). The file type is taken from the first bytes, because on the site a GIF is a kind of video attachment.

**Uploads.** Resumable: `POST https://push.clients6.google.com/upload/` with cookies, `Push-ID`, `X-Tenant-Id: bard-storage`, `X-Client-Pctx` (the page's `Ylro7b`), `X-Goog-Upload-Command: start`, `X-Goog-Upload-Protocol: resumable`, `X-Goog-Upload-Header-Content-Length` and the body `File name: <name>`. Then POST the bytes to the returned `X-Goog-Upload-Url` with `X-Goog-Upload-Command: upload, finalize` and `X-Goog-Upload-Offset: 0`. Form: one multipart POST (field `file`) to `https://content-push.googleapis.com/upload` with `Push-ID` and `X-Tenant-Id`. Both answer with the reference path as plain text.

**Gems.** Create: batchexecute `oMH3Zd` with `[[name, "", prompt, null, null, null, null, null, 0, null, 1, null, null, null, []]]`, the id comes back at `[0]`. Update: `kHv0Vd` with `[gemId, fields + [0]]`.

## Where the facts come from

The request layout, the media positions and the 206 answer match HanaokaYuzu/Gemini-API (PyPI `gemini-webapi` 2.1.1, AGPL-3.0). It was read for the facts and the logic was written anew in JavaScript. Two short URL patterns in `bridge.js` (the placeholder links and the `card_content` link) are the same as in that project. GIF as a video type, the `text/plain` hop, the 8 seconds / 15 tries retry and the resumable upload address come from the Gemini site's own page and scripts.

Nothing in here gets around a sign-in check or fakes a security token. Deep Research needs such a token and is left out for that reason.
